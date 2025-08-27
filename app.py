import pandas as pd
import streamlit as st
import numpy as np
import hashlib
from streamlit_star_rating import st_star_rating
from surprise import Dataset, Reader, KNNBasic
from surprise.model_selection import train_test_split
from surprise.accuracy import mae
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import nltk
from nltk.corpus import stopwords
import matplotlib.pyplot as plt

def load_users(xlsx_file):
    return pd.read_excel(xlsx_file)

def save_users(df, xlsx_file):
    df.to_excel(xlsx_file, index=False)

def load_coffee_shops(xlsx_file):
    return pd.read_excel(xlsx_file)

def save_coffee(df, xlsx_file):
    df.to_excel(xlsx_file, index=False)

def load_ratings(xlsx_file):
    return pd.read_excel(xlsx_file)

def save_ratings(df, xlsx_file):
    df.to_excel(xlsx_file, index=False)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def preprocess_data(coffee_shops_df):
    st.subheader("Step-by-Step Preprocessing")
    coffee_shops_df['content'] = coffee_shops_df['CUISINES'].fillna('') + ' ' + \
                                 coffee_shops_df['Special_Diets'].fillna('') + ' ' + \
                                 coffee_shops_df['Meals'].fillna('') + ' ' + \
                                 coffee_shops_df['Features'].fillna('')

    # Case folding
    coffee_shops_df['content'] = coffee_shops_df['content'].str.lower()
    st.write("After case folding:")
    st.dataframe(coffee_shops_df.head())

    # Cleansing (removing special characters)
    coffee_shops_df['content'] = coffee_shops_df['content'].apply(lambda x: re.sub(r'\W+', ' ', x))
    st.write("After cleansing (removing special characters):")
    st.dataframe(coffee_shops_df.head())

    # Tokenization
    nltk.download('punkt')
    coffee_shops_df['tokens'] = coffee_shops_df['content'].apply(nltk.word_tokenize)
    st.write("After tokenization:")
    st.dataframe(coffee_shops_df[['content', 'tokens']].head())

    # Stopword removal
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))
    coffee_shops_df['tokens'] = coffee_shops_df['tokens'].apply(lambda tokens: [word for word in tokens if word not in stop_words])
    st.write("After stopword removal:")
    st.dataframe(coffee_shops_df[['content', 'tokens']].head())

    unique_words = set(coffee_shops_df['tokens'].sum())
    num_unique_words = len(unique_words)

    print(f"Jumlah fitur coffee shop: {num_unique_words}")
    return coffee_shops_df

def calculate_mae_k_splits(oldratings_df, k_values):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(oldratings_df[['Email Address', 'Coffee Shop', 'Rating']], reader)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    maes = []
    for k in k_values:
        algo = KNNBasic(k=k, sim_options={'name': 'cosine', 'user_based': False})
        algo.fit(trainset)
        predictions = algo.test(testset)
        mae_value = mae(predictions, verbose=False)
        maes.append(mae_value)

    best_k = k_values[np.argmin(maes)]
    return maes, best_k

def plot_mae_k_values(maes, k_values, best_k):
    st.subheader("Hasil Mae pada Collaborative Filtering")
    st.write(f"Best k: {best_k} MAE: {min(maes):.4f}")
    df = pd.DataFrame({'k': k_values, 'MAE': maes})
    st.dataframe(df)
    fig, ax = plt.subplots()
    ax.plot(k_values, maes, marker='o')
    ax.set_xlabel('k (Number of Neighbors)')
    ax.set_ylabel('MAE')
    ax.set_title('MAE for Different k Values')
    ax.axvline(x=best_k, color='r', linestyle='--', label=f'Best k = {best_k}')
    ax.legend()
    st.pyplot(fig)


def get_cf_recommendations(user_id, ratings_df, coffee_shops_df, n=5):
    
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings_df[['Email Address', 'Coffee Shop', 'Rating']], reader)

    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    sim_options = {'name': 'cosine', 'user_based': False}  
    algo = KNNBasic(k=11, min_k=3, sim_options=sim_options)
    algo.fit(trainset)

    print("\nMatriks Similaritas:")
    sim_matrix = algo.sim  
    for i, row in enumerate(sim_matrix):
        print(f"Coffee Shop {i}: {row}")

    rated_shops = ratings_df[ratings_df['Email Address'] == user_id]['Coffee Shop'].tolist()
    all_shops = coffee_shops_df['Coffee Shop'].unique().tolist()
    unrated_shops = [shop for shop in all_shops if shop not in rated_shops]

    predictions = []
    for shop in unrated_shops:
        pred = algo.predict(user_id, shop)
        if pred.details.get('was_impossible', False):
            print(f"Warning: Prediksi untuk {shop} gagal.")
        else:
            predictions.append((shop, pred.est))

    predictions.sort(key=lambda x: x[1], reverse=True)  
    print("Prediksi Tertinggi (Item-Based CF):")
    for shop, score in predictions:
        print(f"{shop}: {score}")

    return predictions[:n]

def preprocess_content(content):
    stop_words = set(stopwords.words('english'))
    content = content.lower() 
    content = re.sub(r'\W+', ' ', content)  
    tokens = nltk.word_tokenize(content)  
    tokens = [word for word in tokens if word not in stop_words]  
    return ' '.join(tokens)  

def get_cbf_recommendations(user_id, ratings_df, coffee_shops_df, n=5):
    user_rated_shops = ratings_df[ratings_df['Email Address'] == user_id]['Coffee Shop'].tolist()

    tfidf = TfidfVectorizer(max_features=5000)
    coffee_shops_df['content'] = (
        coffee_shops_df['CUISINES'].fillna('') + ' ' +
        coffee_shops_df['Special_Diets'].fillna('') + ' ' +
        coffee_shops_df['Meals'].fillna('') + ' ' +
        coffee_shops_df['Features'].fillna('')
    )
    coffee_shops_df['content'] = coffee_shops_df['content'].apply(preprocess_content)
    tfidf_matrix = tfidf.fit_transform(coffee_shops_df['content'])

    cosine_sim = cosine_similarity(tfidf_matrix)

    print("\nMatriks Similaritas:")
    for i, row in enumerate(cosine_sim):
        print(f"Coffee Shop {coffee_shops_df['Coffee Shop'].iloc[i]}: {row}")

    cosine_sim_df = pd.DataFrame(cosine_sim, index=coffee_shops_df['Coffee Shop'], columns=coffee_shops_df['Coffee Shop'])

    sim_scores = pd.Series(dtype='float64')

    for shop in user_rated_shops:
        if shop in cosine_sim_df.columns: 
            sim_scores = sim_scores.add(cosine_sim_df[shop], fill_value=0)
        else:
            print(f"Warning: {shop} not found in content-based similarity matrix.")

    sim_scores = sim_scores[~sim_scores.index.isin(user_rated_shops)]
    
    if len(user_rated_shops) > 0:
        sim_scores /= len(user_rated_shops)

    top_recommendations = sim_scores.sort_values(ascending=False).head(n)
    print("\nHasil rekomendasi Content-Based Filtering:")
    print(top_recommendations)
    return top_recommendations.index.tolist(), top_recommendations.values.tolist()


def get_hybrid_recommendations(user_id, ratings_df, coffee_shops_df, cf_n=5, total_n=10):

    cf_recommendations = get_cf_recommendations(user_id, ratings_df, coffee_shops_df, n=cf_n)
    
    remaining_n = total_n - len(cf_recommendations)

    hybrid_recommendations = []

    for shop, score in cf_recommendations:
        hybrid_recommendations.append((shop, score, 'CF'))

    if remaining_n > 0:
        
        cbf_recommendations, cbf_scores = get_cbf_recommendations(user_id, ratings_df, coffee_shops_df, n=remaining_n)
        
        hybrid_recommendations += [(shop, score, 'CBF') for shop, score in zip(cbf_recommendations, cbf_scores)]

    print("Hasil rekomendasi Hybrid:")
    for shop, score, source in hybrid_recommendations:
        print(f"{shop} (Similarity: {score:.4f}, Source: {source})")

    return hybrid_recommendations[:total_n]

def login_user(users_df, ratings_df):
    email = st.session_state.email_input
    password = st.session_state.password_input

    if email == "admin" and password == "admin":
        st.session_state.admin = True
        st.success("Admin login successful!")
        st.session_state.user_email = email
        return

    if email in users_df['Email'].values:
        hashed_password = hash_password(password)
        stored_password = users_df[users_df['Email'] == email]['Password'].values[0]
        if hashed_password == stored_password:
            st.session_state.user_email = email
            st.success(f"Login successful for {email}.")
            return
        else:
            st.error("Incorrect password.")
    else:
        if email in ratings_df['Email Address'].values:
            hashed_email = hash_password(email)
            if hashed_email == hash_password(password):
                new_user = {'Email': email, 'Password': hashed_email}
                users_df = pd.concat([users_df, pd.DataFrame([new_user])], ignore_index=True)
                save_users(users_df, 'users.xlsx')
                st.session_state.user_email = email
                st.success(f"Login successful for {email}. Password has been set.")
                return
            else:
                st.error("Incorrect password.")
        else:
            st.error("Email not found. Please register.")

def logout():
    st.session_state.user_email = None
    st.session_state.admin = False
    st.session_state.email_input = ""
    st.session_state.password_input = ""

def display_login_or_register_interface():
    if st.session_state.is_registering:
        display_registration_interface()
    else:
        display_login_interface()

def display_registration_interface(users_df, ratings_df):
    st.header("Register")

    email = st.text_input("Enter your email to register:")
    password = st.text_input("Enter your password:", type="password")

    if st.button("Register"):
        if email in users_df['Email'].values:
            st.error("User with this email already exists. Please log in.")
        else:
            if not password:
                st.error("Password cannot be empty.")
            else:
                hashed_password = hash_password(password)
                new_user = {'Email': email, 'Password': hashed_password}
                users_df = pd.concat([users_df, pd.DataFrame([new_user])], ignore_index=True)
                save_users(users_df, 'users.xlsx')
                st.success(f"Account created for {email}! Please log in.")
                
                set_login_state()
    
    if st.button("Already have an account? Log in", on_click=set_login_state):
        pass

    return users_df

def display_login_interface(users_df, ratings_df):
    st.header("Login")
    
    st.text_input("Enter your email:", key="email_input")
    st.text_input("Enter your password:", type="password", key="password_input")
    
    st.button("Login", on_click=login_user, args=(users_df, ratings_df))
    st.button("Don't have an account? Register", on_click=set_register_state)

def calculate_mae(predictions, true_ratings):
    differences = np.abs(np.array(predictions) - np.array(true_ratings))
    mae = np.mean(differences)
    return mae

def update_coffee_shop_features(coffee_shops_df):
    st.header("Tambah Fitur Coffee Shop")

    selected_shop = st.selectbox("Pilih Coffee Shop", sorted(coffee_shops_df['Coffee Shop'].unique()))

    current_cuisines = coffee_shops_df.loc[coffee_shops_df['Coffee Shop'] == selected_shop, 'CUISINES'].values[0]
    current_special_diets = coffee_shops_df.loc[coffee_shops_df['Coffee Shop'] == selected_shop, 'Special_Diets'].values[0]
    current_meals = coffee_shops_df.loc[coffee_shops_df['Coffee Shop'] == selected_shop, 'Meals'].values[0]
    current_features = coffee_shops_df.loc[coffee_shops_df['Coffee Shop'] == selected_shop, 'Features'].values[0]

    st.write(f"**Cuisines:** {current_cuisines if not pd.isna(current_cuisines) else 'Tidak ada'}")
    st.write(f"**Special Diets:** {current_special_diets if not pd.isna(current_special_diets) else 'Tidak ada'}")
    st.write(f"**Meals:** {current_meals if not pd.isna(current_meals) else 'Tidak ada'}")
    st.write(f"**Features:** {current_features if not pd.isna(current_features) else 'Tidak ada'}")

    category = st.radio("Pilih Kategori Fitur Baru:", ["CUISINES", "Special_Diets", "Meals", "Features"])

    new_feature = st.text_area("Masukkan Fitur Baru (Pisahkan dengan koma):")

    if st.button("Update Features"):
        if category == "CUISINES":
            updated_cuisines = f"{current_cuisines}, {new_feature}" if not pd.isna(current_cuisines) else new_feature
            coffee_shops_df.loc[coffee_shops_df['Coffee Shop'] == selected_shop, 'CUISINES'] = updated_cuisines
        elif category == "Special_Diets":
            updated_special_diets = f"{current_special_diets}, {new_feature}" if not pd.isna(current_special_diets) else new_feature
            coffee_shops_df.loc[coffee_shops_df['Coffee Shop'] == selected_shop, 'Special_Diets'] = updated_special_diets
        elif category == "Meals":
            updated_meals = f"{current_meals}, {new_feature}" if not pd.isna(current_meals) else new_feature
            coffee_shops_df.loc[coffee_shops_df['Coffee Shop'] == selected_shop, 'Meals'] = updated_meals
        elif category == "Features":
            updated_features = f"{current_features}, {new_feature}" if not pd.isna(current_features) else new_feature
            coffee_shops_df.loc[coffee_shops_df['Coffee Shop'] == selected_shop, 'Features'] = updated_features

        
        save_coffee(coffee_shops_df, 'datacoffeeshop.xlsx')
        st.success(f"Fitur untuk {selected_shop} telah diperbarui di kategori {category}!")


def main():
    st.title("Sistem Rekomendasi Coffee Shop")

    ratings_df = load_ratings('datarating.xlsx')
    coffee_shops_df = pd.read_excel('datacoffeeshop.xlsx')
    users_df = load_users('users.xlsx')

    if 'user_email' not in st.session_state:
        st.session_state.user_email = None
    if 'admin' not in st.session_state:
        st.session_state.admin = False
    if 'is_registering' not in st.session_state:
        st.session_state.is_registering = True
    if 'email' not in st.session_state:
        st.session_state.email = ""
    if 'password' not in st.session_state:
        st.session_state.password = ""

    if st.session_state.user_email is not None:
        display_logged_in_interface(st.session_state.user_email, st.session_state.admin, ratings_df, coffee_shops_df)
    else:
        if st.session_state.is_registering:
            users_df = display_registration_interface(users_df, ratings_df)
        else:
            display_login_interface(users_df, ratings_df)

def display_logged_in_interface(user_email, is_admin, ratings_df, coffee_shops_df):
    if is_admin:
        st.sidebar.header(f"Selamat Datang, Admin ({user_email})!")
        menu_option = st.sidebar.selectbox("Admin Menu", ["Preprocessing", "MAE", "Evaluasi Precision, Recall, dan F1", "Tambah Fitur Coffee Shop"])

        if menu_option == "Preprocessing":
            preprocess_data(coffee_shops_df)
        elif menu_option == "MAE":
            oldratings_df = pd.read_excel('ratingg.xlsx')
            k_values = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]
            maes, best_k = calculate_mae_k_splits(oldratings_df, k_values)
            plot_mae_k_values(maes, k_values, best_k)
        elif menu_option == "Evaluasi Precision, Recall, dan F1":
            st.header("Evaluasi Precision, Recall, dan F1 Score")
            
            precision_data = {
                "@6": ["83,33%", "80,00%", "84,67%"],
                "@8": ["77,50%", "78,00%", "84,00%"],
                "@10": ["76,00%", "75,20%", "83,60%"],
                "Rata-rata": ["78,94%", "77,73%", "84,09%"]
            }
            recall_data = {
                "@6": ["66,50%", "64,18%", "60,83%"],
                "@8": ["81,81%", "83,13%", "80,38%"],
                "@10": ["100,00%", "100,00%", "100,00%"],
                "Rata-rata": ["82,77%", "82,44%", "80,40%"]
            }
            f1_score_data = {
                "@6": ["73,79%", "71,08%", "70,65%"],
                "@8": ["79,41%", "80,31%", "81,98%"],
                "@10": ["86,16%", "85,66%", "90,87%"],
                "Rata-rata": ["79,79%", "79,02%", "81,17%"]
            }

            st.subheader("Precision")
            st.table(pd.DataFrame(precision_data, index=["CF", "CBF", "Hybrid"]))
            st.image("precision.png", caption="Precision Evaluation", use_column_width=True)

            st.subheader("Recall")
            st.table(pd.DataFrame(recall_data, index=["CF", "CBF", "Hybrid"]))
            st.image("recall.png", caption="Recall Evaluation", use_column_width=True)

            st.subheader("F1 Score")
            st.table(pd.DataFrame(f1_score_data, index=["CF", "CBF", "Hybrid"]))
            st.image("f1score.png", caption="F1 Score Evaluation", use_column_width=True)
        elif menu_option == "Tambah Fitur Coffee Shop":
            update_coffee_shop_features(coffee_shops_df)

    else:
        st.sidebar.header(f"Welcome, {user_email}!")
        user_ratings_count = len(ratings_df[ratings_df['Email Address'] == user_email])

        menu_options = ["Rating Coffee Shop", "Filter Coffee Shop"]
        if user_ratings_count >= 5:
            menu_options.extend([
                "Rekomendasi Content-Based", 
                "Rekomendasi Collaborative", 
                "Rekomendasi Hybrid"
            ])

        menu_option = st.sidebar.selectbox("Menu", menu_options)

        if menu_option == "Rating Coffee Shop":
            display_rating_interface(user_email, ratings_df, coffee_shops_df)
        elif menu_option == "Filter Coffee Shop":
            display_filter_interface(coffee_shops_df)
        elif menu_option == "Rekomendasi Content-Based":
            display_content_based_recommendation(user_email, ratings_df, coffee_shops_df)
        elif menu_option == "Rekomendasi Collaborative":
            display_collaborative_recommendation(user_email, ratings_df, coffee_shops_df)
        elif menu_option == "Rekomendasi Hybrid":
            display_recommendation_interface(user_email, ratings_df, coffee_shops_df)

    st.sidebar.button("Logout", on_click=logout)

def display_login_or_register_interface(users_df, ratings_df):
    if st.session_state.is_registering:
        display_registration_interface(users_df, ratings_df)
    else:
        display_login_interface(users_df, ratings_df)

def set_login_state():
    st.session_state.is_registering = False

def set_register_state():
    st.session_state.is_registering = True

def display_rating_interface(user_email, ratings_df, coffee_shops_df):
    st.header("Rating Coffee Shop")

    coffee_shop = st.selectbox('Pilih Coffee Shop', sorted(coffee_shops_df['Coffee Shop'].unique()))
    rating = st_star_rating(label="", maxValue=5, defaultValue=3)
    # features = st.text_input("Enter Features:")
    # coffee_shops_df = pd.concat([coffee_shops_df, pd.DataFrame([])], ignore_index=True)
    # save_coffee(coffee_shops_df, 'datacoffeeshop.xlsx')
    # if st.button('Submit Features'):
    #     if ((coffee_shops_df['Features'] == features)).any():
    #         coffee_shops_df.loc[(ratings_df['Email Address'] == user_email) & (ratings_df['Coffee Shop'] == coffee_shop), 'Rating'] = rating
    #         st.success(f"Updated rating for {coffee_shop} to {rating}!")

    if st.button('Submit Rating'):
        if ((ratings_df['Email Address'] == user_email) & (ratings_df['Coffee Shop'] == coffee_shop)).any():
            ratings_df.loc[(ratings_df['Email Address'] == user_email) & (ratings_df['Coffee Shop'] == coffee_shop), 'Rating'] = rating
            st.success(f"Updated rating for {coffee_shop} to {rating}!")
        else:
            new_rating = pd.DataFrame({'Email Address': [user_email], 'Coffee Shop': [coffee_shop], 'Rating': [rating]})
            ratings_df = pd.concat([ratings_df, new_rating], ignore_index=True)
            st.success(f"Added new rating for {coffee_shop}: {rating}!")

        save_ratings(ratings_df, 'datarating.xlsx')

    st.header(f"List Rating Coffee Shop")
    user_ratings = ratings_df[ratings_df['Email Address'] == user_email][['Coffee Shop', 'Rating']]
    user_ratings['Rating'] = user_ratings['Rating'].astype(int)
    st.write(user_ratings.to_html(index=False), unsafe_allow_html=True)

def display_recommendation_interface(user_email, ratings_df, coffee_shops_df): 
    st.header("Hasil Rekomendasi Hybrid")
    user_ratings = ratings_df[ratings_df['Email Address'] == user_email]
    num_ratings = len(user_ratings)

    if num_ratings >= 5:
        recommendations = get_hybrid_recommendations(user_email, ratings_df, coffee_shops_df, cf_n=5, total_n=10)
        st.write("10 Coffee Shop Teratas:")

        for i, (shop, score, source) in enumerate(recommendations, start=1):
            if score is not None:
                st.write(f"{i}. {shop} (Prediksi: {score:.2f}, Sumber: {source})")
            else:
                st.write(f"{i}. {shop} (Sumber: {source})")
    else:
        st.write("Beri Rating Pada Coffee Shop Untuk Mendapatkan Rekomendasi.")

def display_collaborative_recommendation(user_email, ratings_df, coffee_shops_df):
    st.header("Hasil Rekomendasi Collaborative Filtering")
    recommendations = get_cf_recommendations(user_email, ratings_df, coffee_shops_df, n=10)
    for i, (shop, score) in enumerate(recommendations, start=1):
        st.write(f"{i}. {shop} (Prediksi Rating : {score:.2f})")

def display_content_based_recommendation(user_email, ratings_df, coffee_shops_df):
    st.header("Hasil Rekomendasi Content-Based Filtering")
    
    recommendations, similarity_scores = get_cbf_recommendations(user_email, ratings_df, coffee_shops_df, n=10)
    
    for i, (shop, score) in enumerate(zip(recommendations, similarity_scores), start=1):
        st.write(f"{i}. {shop} (Nilai Similaritas : {score:.2f})")

def display_filter_interface(coffee_shops_df):
    st.header("Filter Coffee Shop Berdasarkan Fitur")

    cuisines_list = coffee_shops_df['CUISINES'].dropna().str.split(',').explode().str.strip().unique()
    special_diets_list = coffee_shops_df['Special_Diets'].dropna().str.split(',').explode().str.strip().unique()
    meals_list = coffee_shops_df['Meals'].dropna().str.split(',').explode().str.strip().unique()
    features_list = coffee_shops_df['Features'].dropna().str.split(',').explode().str.strip().unique()

    unique_cuisines = sorted(cuisines_list)
    unique_special_diets = sorted(special_diets_list)
    unique_meals = sorted(meals_list)
    unique_features = sorted(features_list)

    selected_cuisines = st.multiselect('Select cuisines', options=unique_cuisines)
    selected_special_diets = st.multiselect('Select special diets', options=unique_special_diets)
    selected_meals = st.multiselect('Select Meals', options=unique_meals)
    selected_features = st.multiselect('Select Features', options=unique_features)

    search_query = ' '.join(selected_cuisines + selected_special_diets + selected_meals + selected_features)
    
    if search_query:
        
        coffee_shops_df['content'] = coffee_shops_df['CUISINES'].fillna('') + ' ' + \
                                     coffee_shops_df['Special_Diets'].fillna('') + ' ' + \
                                     coffee_shops_df['Meals'].fillna('') + ' ' + \
                                     coffee_shops_df['Features'].fillna('')

        tfidf = TfidfVectorizer(max_features=5000)
        tfidf_matrix = tfidf.fit_transform(coffee_shops_df['content'])

        query_vector = tfidf.transform([search_query])

        cosine_similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()

        similarity_df = pd.DataFrame({
            'Coffee Shop': coffee_shops_df['Coffee Shop'],
            'Similarity': cosine_similarities
        }).sort_values(by='Similarity', ascending=False).head(10)

        print("Coffee Shop Berdasarkan Pilihan Fitur:")
        print(similarity_df[['Coffee Shop', 'Similarity']])
        st.write("Top Coffee Shops Based on Your Selection:")
        st.write(similarity_df[['Coffee Shop', 'Similarity']].to_html(index=False), unsafe_allow_html=True)
    else:
        st.write("Pilih Salah Satu Fitur dari cuisines, special diets, meals, atau features.")

if __name__ == "__main__":
    main()



