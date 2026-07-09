import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity

class RecipeRecommender:
    def __init__(self, model_path='data/best_model.pkl', 
                 nutrition_path='data/nutrition_facts.csv',
                 recipes_path='data/epi_r.csv',
                 url_path='data/similar_recipes.csv',
                 ingredients_path='data/ingredients_list.csv'):
        self.model = joblib.load(model_path)
        self.nutrition_df = pd.read_csv(nutrition_path, index_col=0)
        self.recipes_df = pd.read_csv(recipes_path)
        self.url_df = pd.read_csv(url_path)
        
        self.url_dict = dict(zip(self.url_df['title'], self.url_df['url']))
        
        ingredients_df = pd.read_csv(ingredients_path)
        self.ingredients = ingredients_df['ingredient'].tolist()
        
        self.class_mapping = {'bad': 0, 'so-so': 1, 'great': 2}
        self.class_names = ['bad', 'so-so', 'great']
        
        self.recipe_vectors = self.recipes_df[self.ingredients].values

    def predict_rating(self, ingredients):
        feature_vector = self._create_feature_vector(ingredients)
        feature_df = pd.DataFrame([feature_vector], columns=self.ingredients)
        prediction = self.model.predict(feature_df)[0]
        
        if isinstance(prediction, str):
            return prediction
        
        inv_mapping = {v: k for k, v in self.class_mapping.items()}
        return inv_mapping.get(prediction, 'so-so')

    def get_nutrition_facts(self, ingredients):
        facts = {}
        for ing in ingredients:
            if ing in self.nutrition_df.index:
                facts[ing] = self.nutrition_df.loc[ing].to_dict()
            else:
                facts[ing] = None
        return facts

    def find_similar_recipes(self, ingredients, top_n=3, threshold=0.1):
        query_vector = self._create_feature_vector(ingredients).reshape(1, -1)
        similarities = cosine_similarity(query_vector, self.recipe_vectors)[0]
        similar_indices = np.where(similarities > threshold)[0]
        
        if len(similar_indices) == 0:
            return []
        
        sorted_indices = similar_indices[np.argsort(similarities[similar_indices])[::-1]]
        top_indices = sorted_indices[:top_n]
        
        results = []
        for idx in top_indices:
            row = self.recipes_df.iloc[idx]
            title = row['title']
            results.append({
                'title': title,
                'rating': row['rating'],
                'url': self.url_dict.get(title, 'URL not available'),
                'similarity': similarities[idx]
            })
        
        return results

    def _create_feature_vector(self, ingredients):
        feature_dict = {ing: 0 for ing in self.ingredients}
        for ing in ingredients:
            if ing in feature_dict:
                feature_dict[ing] = 1
        return np.array(list(feature_dict.values()))

def load_model(path='data/best_model.pkl'):
    return joblib.load(path)

def load_nutrition_facts(path='data/nutrition_facts.csv'):
    return pd.read_csv(path, index_col=0)

def load_recipes(path='data/epi_r.csv'):
    return pd.read_csv(path)

if __name__ == '__main__':
    print("="*60)
    print("ТЕСТИРОВАНИЕ КЛАССА RecipeRecommender")
    print("="*60)
    
    recommender = RecipeRecommender()
    test_ingredients = ['bread', 'avocado', 'cheese', 'garlic']
    
    print(f"\nИнгредиенты: {test_ingredients}")
    
    rating_class = recommender.predict_rating(test_ingredients)
    print(f"\n1. Предсказанный класс: {rating_class}")
    
    print("\n2. Пищевая ценность:")
    nutrition = recommender.get_nutrition_facts(test_ingredients)
    for ing, facts in nutrition.items():
        if facts:
            print(f"   {ing}:")
            for nutrient, value in list(facts.items())[:5]:
                print(f"      {nutrient}: {value}%")
        else:
            print(f"   {ing}: данные не найдены")
    
    print("\n3. Похожие рецепты:")
    similar = recommender.find_similar_recipes(test_ingredients, top_n=3)
    if similar:
        for i, recipe in enumerate(similar, 1):
            print(f"   {i}. {recipe['title']}")
            print(f"      Рейтинг: {recipe['rating']}")
            print(f"      Схожесть: {recipe['similarity']:.3f}")
            print(f"      URL: {recipe['url']}")
    else:
        print("   Похожих рецептов не найдено")
    
    print("\n" + "="*60)
    print("✅ ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")
    print("="*60)