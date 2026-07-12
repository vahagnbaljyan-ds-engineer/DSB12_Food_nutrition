#!/usr/bin/env python3
"""
Модуль для создания приложения "умного диетолога"

Этот модуль содержит классы для:
1. Предсказания вкусности блюд по ингредиентам
2. Получения питательной информации об ингредиентах  
3. Поиска похожих рецептов
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple, Optional


class RatingPredictor:
    """Класс для предсказания рейтинга блюда по ингредиентам"""
    
    def __init__(self, model_path: str = 'datasets/best_model.pkl', 
                 ingredients_path: str = 'datasets/ingredient_columns.txt'):
        """
        Инициализация предсказателя рейтинга
        
        Args:
            model_path: путь к сохраненной модели
            ingredients_path: путь к файлу со списком ингредиентов
        """
        self.model = None
        self.ingredient_columns = []
        self.load_model(model_path)
        self.load_ingredients(ingredients_path)
    
    def load_model(self, model_path: str) -> None:
        """Загружает обученную модель"""
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✅ Модель загружена из {model_path}")
        except FileNotFoundError:
            print(f"❌ Файл модели {model_path} не найден!")
            self.model = None
    
    def load_ingredients(self, ingredients_path: str) -> None:
        """Загружает список ингредиентов"""
        try:
            with open(ingredients_path, 'r', encoding='utf-8') as f:
                self.ingredient_columns = [line.strip() for line in f.readlines()]
            print(f"✅ Загружено {len(self.ingredient_columns)} ингредиентов")
        except FileNotFoundError:
            print(f"❌ Файл ингредиентов {ingredients_path} не найден!")
            self.ingredient_columns = []
    
    def create_ingredients_vector(self, ingredients: List[str]) -> np.ndarray:
        """
        Создает вектор ингредиентов для модели
        
        Args:
            ingredients: список названий ингредиентов
            
        Returns:
            numpy array с бинарными значениями для каждого ингредиента
        """
        vector = np.zeros(len(self.ingredient_columns))
        found_ingredients = []
        missing_ingredients = []
        
        for ingredient in ingredients:
            original_ingredient = ingredient.lower().strip()
            matched_ingredient = self.find_ingredient_match(original_ingredient)
            
            if matched_ingredient:
                idx = self.ingredient_columns.index(matched_ingredient)
                vector[idx] = 1
                found_ingredients.append(original_ingredient)  # Сохраняем оригинальное название
            else:
                missing_ingredients.append(original_ingredient)
        
        return vector, found_ingredients, missing_ingredients
    
    def validate_ingredients(self, ingredients: List[str]) -> Tuple[List[str], List[str]]:
        """
        Проверяет какие ингредиенты есть в базе, а каких нет
        
        Args:
            ingredients: список ингредиентов для проверки
            
        Returns:
            кортеж (найденные_ингредиенты, отсутствующие_ингредиенты)
        """
        found = []
        missing = []
        
        for ingredient in ingredients:
            original_ingredient = ingredient.lower().strip()
            matched_ingredient = self.find_ingredient_match(original_ingredient)
            
            if matched_ingredient:
                found.append(original_ingredient)
            else:
                missing.append(original_ingredient)
                
        return found, missing
    
    def predict_rating(self, ingredients: List[str]) -> Tuple[str, List[str], List[str]]:
        """
        Предсказывает категорию рейтинга для списка ингредиентов
        
        Args:
            ingredients: список ингредиентов
            
        Returns:
            кортеж (предсказанная_категория, найденные_ингредиенты, отсутствующие_ингредиенты)
        """
        if not self.model:
            return "unknown", [], ingredients
        
        vector, found_ingredients, missing_ingredients = self.create_ingredients_vector(ingredients)
        
        if len(found_ingredients) == 0:
            return "unknown", [], missing_ingredients
        
        # Создаем DataFrame с именованными колонками для устранения предупреждения sklearn
        vector_df = pd.DataFrame([vector], columns=self.ingredient_columns)
        prediction = self.model.predict(vector_df)[0]
        return prediction, found_ingredients, missing_ingredients
    
    def find_ingredient_match(self, ingredient: str) -> Optional[str]:
        """
        Находит совпадение ингредиента в базе данных с учетом синонимов
        
        Args:
            ingredient: название ингредиента для поиска
            
        Returns:
            найденное название из базы или None
        """
        ingredient = ingredient.lower().strip()
        
        # Сначала проверяем точное совпадение
        if ingredient in self.ingredient_columns:
            return ingredient
            
        # Затем проверяем частичные совпадения и синонимы
        for column_ingredient in self.ingredient_columns:
            # Случай: milk -> milk/cream (но не buttermilk)
            if ingredient == 'milk' and column_ingredient.startswith('milk') and '/' in column_ingredient:
                return column_ingredient
            # Случай: jam -> jam or jelly
            if ingredient == 'jam' and 'jam' in column_ingredient and 'or' in column_ingredient:
                return column_ingredient
            # Общий случай: ингредиент содержится в названии колонки
            if ingredient in column_ingredient.split('/')[0].split(' or ')[0] and ingredient != 'milk':
                return column_ingredient
                
        return None

class NutritionAnalyzer:
    """Класс для анализа питательной ценности ингредиентов"""
    
    def __init__(self, nutrition_path: str = 'datasets/nutrition_facts.csv'):
        """
        Инициализация анализатора питательности
        
        Args:
            nutrition_path: путь к файлу с данными о питательности
        """
        self.nutrition_data = None
        self.daily_values = {
            'Protein': 50, 'Total Fat': 65, 'Saturated Fat': 20,
            'Total Carbohydrate': 300, 'Dietary Fiber': 25, 'Total Sugars': 50,
            'Sodium': 2300, 'Potassium': 3500, 'Calcium': 1300, 'Iron': 18,
            'Vitamin A': 900, 'Vitamin C': 90, 'Vitamin D': 20, 'Vitamin E': 15,
            'Vitamin K': 120, 'Thiamin': 1.2, 'Riboflavin': 1.3, 'Niacin': 16,
            'Vitamin B6': 1.7, 'Folate': 400, 'Vitamin B12': 2.4, 'Biotin': 30,
            'Pantothenic Acid': 5, 'Phosphorus': 1250, 'Iodine': 150,
            'Magnesium': 420, 'Zinc': 11, 'Selenium': 55, 'Copper': 0.9,
            'Manganese': 2.3, 'Chromium': 35, 'Molybdenum': 45
        }
        self.load_nutrition_data(nutrition_path)
    
    def load_nutrition_data(self, nutrition_path: str) -> None:
        """Загружает данные о питательности"""
        try:
            self.nutrition_data = pd.read_csv(nutrition_path, index_col=0)
            print(f"Данные о питательности загружены: {self.nutrition_data.shape}")
        except FileNotFoundError:
            print(f"Файл питательности {nutrition_path} не найден!")
            self.nutrition_data = None
    
    def get_nutrition_facts(self, ingredients: List[str]) -> Dict[str, Dict[str, float]]:
        """
        Получает питательную информацию для списка ингредиентов
        
        Args:
            ingredients: список ингредиентов
            
        Returns:
            словарь с питательной информацией для каждого ингредиента
        """
        if self.nutrition_data is None:
            return {}
        
        nutrition_info = {}
        
        for ingredient in ingredients:
            ingredient = ingredient.lower().strip()
            if ingredient in self.nutrition_data.index:
                ingredient_nutrition = {}
                for nutrient in self.nutrition_data.columns:
                    value = self.nutrition_data.loc[ingredient, nutrient]
                    if pd.notna(value) and value > 0:
                        # Рассчитываем процент от дневной нормы
                        if nutrient in self.daily_values:
                            dv_percent = (value / self.daily_values[nutrient]) * 100
                            ingredient_nutrition[nutrient] = {
                                'value': value,
                                'daily_value_percent': dv_percent
                            }
                        else:
                            ingredient_nutrition[nutrient] = {
                                'value': value,
                                'daily_value_percent': 0
                            }
                
                nutrition_info[ingredient] = ingredient_nutrition
        
        return nutrition_info


class RecipeFinder:
    """Класс для поиска похожих рецептов"""
    
    def __init__(self, recipes_db_path: str = 'datasets/recipes_database.pkl',
                 ingredients_path: str = 'datasets/ingredient_columns.txt'):
        """
        Инициализация поисковика рецептов
        
        Args:
            recipes_db_path: путь к базе данных рецептов
            ingredients_path: путь к файлу со списком ингредиентов
        """
        self.recipes_database = []
        self.ingredient_columns = []
        self.load_recipes_database(recipes_db_path)
        self.load_ingredients(ingredients_path)
    
    def load_recipes_database(self, recipes_db_path: str) -> None:
        """Загружает базу данных рецептов"""
        try:
            with open(recipes_db_path, 'rb') as f:
                self.recipes_database = pickle.load(f)
            print(f"База рецептов загружена: {len(self.recipes_database)} рецептов")
        except FileNotFoundError:
            print(f"База рецептов {recipes_db_path} не найдена!")
            self.recipes_database = []
    
    def load_ingredients(self, ingredients_path: str) -> None:
        """Загружает список ингредиентов"""
        try:
            with open(ingredients_path, 'r', encoding='utf-8') as f:
                self.ingredient_columns = [line.strip() for line in f.readlines()]
        except FileNotFoundError:
            print(f"Файл ингредиентов {ingredients_path} не найден!")
            self.ingredient_columns = []
    
    def find_similar_recipes(self, ingredients: List[str], top_n: int = 3) -> List[Dict]:
        """
        Находит похожие рецепты на основе ингредиентов
        
        Args:
            ingredients: список ингредиентов
            top_n: количество рецептов для возврата
            
        Returns:
            список словарей с информацией о похожих рецептах
        """
        if not self.recipes_database or not self.ingredient_columns:
            return []
        
        # Создаем вектор входных ингредиентов
        input_vector = np.zeros(len(self.ingredient_columns))
        for ingredient in ingredients:
            ingredient = ingredient.lower().strip()
            if ingredient in self.ingredient_columns:
                idx = self.ingredient_columns.index(ingredient)
                input_vector[idx] = 1
        
        # Вычисляем схожесть с каждым рецептом
        similarities = []
        for recipe in self.recipes_database:
            # Используем готовый вектор ингредиентов из рецепта
            if 'ingredients_vector' in recipe:
                recipe_vector = np.array(recipe['ingredients_vector'])
                # Конвертируем в бинарный вектор (0 или 1)
                recipe_vector = (recipe_vector > 0).astype(int)
            else:
                recipe_vector = np.zeros(len(self.ingredient_columns))
            
            # Вычисляем косинусную схожесть
            if np.sum(recipe_vector) > 0:  # Только если в рецепте есть ингредиенты
                similarity = cosine_similarity([input_vector], [recipe_vector])[0][0]
                similarities.append((similarity, recipe))
            else:
                similarities.append((0, recipe))
        
        # Сортируем по убыванию схожести
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        # Возвращаем топ-N похожих рецептов
        similar_recipes = []
        for similarity, recipe in similarities[:top_n]:
            if similarity > 0:  # Только если есть общие ингредиенты
                similar_recipes.append({
                    'title': recipe['title'],
                    'rating': recipe['rating'],
                    'similarity': similarity,
                    'url': recipe['url']
                })
        
        return similar_recipes


class NutritionistApp:
    """Главный класс приложения - объединяет все компоненты"""
    
    def __init__(self):
        """Инициализация приложения"""
        self.rating_predictor = RatingPredictor()
        self.nutrition_analyzer = NutritionAnalyzer()
        self.recipe_finder = RecipeFinder()
        self.menu_generator = MenuGenerator(self.nutrition_analyzer, self.recipe_finder)
    
    def analyze_ingredients(self, ingredients: List[str]) -> Dict:
        """
        Полный анализ списка ингредиентов
        
        Args:
            ingredients: список ингредиентов
            
        Returns:
            словарь с результатами анализа
        """
        # Предсказание рейтинга (обновленная версия с missing ingredients)
        rating_category, found_ingredients, missing_ingredients = self.rating_predictor.predict_rating(ingredients)
        
        # Анализ питательности (проверяем оригинальные ингредиенты)
        nutrition_facts = self.nutrition_analyzer.get_nutrition_facts(ingredients)
        
        # Поиск похожих рецептов (только если есть найденные ингредиенты)
        if found_ingredients:
            similar_recipes = self.recipe_finder.find_similar_recipes(found_ingredients)
        else:
            similar_recipes = []
        
        return {
            'rating_prediction': rating_category,
            'found_ingredients': found_ingredients,
            'missing_ingredients': missing_ingredients,
            'nutrition_facts': nutrition_facts,
            'similar_recipes': similar_recipes
        }
    
    def generate_daily_menu(self) -> str:
        """
        Генерирует дневное меню
        
        Returns:
            отформатированное дневное меню
        """
        daily_menu = self.menu_generator.generate_daily_menu()
        return self.menu_generator.format_daily_menu(daily_menu)


class MenuGenerator:
    """Класс для генерации дневного меню"""
    
    def __init__(self, nutrition_analyzer: NutritionAnalyzer, recipe_finder: RecipeFinder):
        """
        Инициализация генератора меню
        
        Args:
            nutrition_analyzer: анализатор питательности
            recipe_finder: поисковик рецептов
        """
        self.nutrition_analyzer = nutrition_analyzer
        self.recipe_finder = recipe_finder
        
        # Целевые проценты от дневной нормы для каждого приема пищи
        self.meal_nutrition_targets = {
            'breakfast': 0.25,  # 25% от дневной нормы
            'lunch': 0.40,      # 40% от дневной нормы  
            'dinner': 0.35      # 35% от дневной нормы
        }
    
    def classify_meal_type(self, recipe_title: str) -> str:
        """
        Определяет тип блюда по названию рецепта
        
        Args:
            recipe_title: название рецепта
            
        Returns:
            тип блюда: 'breakfast', 'lunch', или 'dinner'
        """
        title_lower = recipe_title.lower()
        
        # Ключевые слова для завтрака
        breakfast_keywords = [
            'muffin', 'omelette', 'omelet', 'pancake', 'waffle', 'cereal', 'granola',
            'toast', 'bagel', 'croissant', 'coffee', 'tea', 'breakfast', 'morning',
            'egg', 'bacon', 'sausage', 'hash', 'smoothie', 'yogurt', 'fruit salad'
        ]
        
        # Ключевые слова для ужина
        dinner_keywords = [
            'roast', 'steak', 'grilled', 'baked', 'braised', 'casserole', 'stew',
            'soup', 'dinner', 'evening', 'main course', 'entree', 'pasta', 'risotto',
            'curry', 'beef', 'pork', 'lamb', 'chicken breast', 'salmon', 'fish'
        ]
        
        # Проверяем на завтрак
        for keyword in breakfast_keywords:
            if keyword in title_lower:
                return 'breakfast'
        
        # Проверяем на ужин  
        for keyword in dinner_keywords:
            if keyword in title_lower:
                return 'dinner'
        
        # По умолчанию - обед
        return 'lunch'
    
    def calculate_recipe_nutrition(self, recipe: dict) -> dict:
        """
        Рассчитывает питательность рецепта на основе его ингредиентов
        
        Args:
            recipe: словарь с данными рецепта
            
        Returns:
            словарь с питательными веществами
        """
        # Получаем ингредиенты из вектора
        ingredients_vector = recipe['ingredients_vector']
        ingredient_names = []
        
        # Список тегов/категорий, которые не являются ингредиентами
        non_ingredient_tags = {
            'fat', 'low fat', 'no fat', 'dairy', 'back to school', 'breakfast', 'brunch', 
            'lunch', 'dinner', 'kid-friendly', 'mixer', 'summer', 'fall', 'winter', 'spring',
            'quick', 'easy', 'vegetarian', 'vegan', 'gluten-free', 'low carb', 'no sugar added',
            'herb', 'spice', 'fish', 'meat', 'seafood', 'poultry', 'cheese', 'bread',
            'appetizer', 'main course', 'dessert', 'side dish', 'snack', 'beverage'
        }
        
        for i, value in enumerate(ingredients_vector):
            if value > 0 and i < len(self.recipe_finder.ingredient_columns):
                ingredient = self.recipe_finder.ingredient_columns[i]
                # Фильтруем теги, оставляем только реальные ингредиенты
                if ingredient not in non_ingredient_tags and len(ingredient) > 2:
                    ingredient_names.append(ingredient)
        
        # Ограичиваем количество ингредиентов для более реалистичного расчета
        if len(ingredient_names) > 6:
            ingredient_names = ingredient_names[:6]
        
        # Получаем питательность для найденных ингредиентов
        nutrition_facts = self.nutrition_analyzer.get_nutrition_facts(ingredient_names)
        
        # Суммируем питательность всех ингредиентов с поправочным коэффициентом
        total_nutrition = {}
        ingredient_count = len(nutrition_facts)
        
        if ingredient_count > 0:
            # Уменьшаем значения для более реалистичной питательности
            scaling_factor = 0.6 if ingredient_count > 3 else 0.8
            
            for ingredient, nutrients in nutrition_facts.items():
                for nutrient, data in nutrients.items():
                    if nutrient not in total_nutrition:
                        total_nutrition[nutrient] = 0
                    total_nutrition[nutrient] += data['daily_value_percent'] * scaling_factor
        
        return total_nutrition, ingredient_names
    
    def generate_daily_menu(self) -> dict:
        """
        Генерирует дневное меню из трех рецептов
        
        Returns:
            словарь с рецептами для завтрака, обеда и ужина
        """
        # Классифицируем все рецепты по типам
        recipes_by_type = {'breakfast': [], 'lunch': [], 'dinner': []}
        
        for recipe in self.recipe_finder.recipes_database:
            meal_type = self.classify_meal_type(recipe['title'])
            nutrition, ingredients = self.calculate_recipe_nutrition(recipe)
            
            recipe_data = {
                'recipe': recipe,
                'nutrition': nutrition,
                'ingredients': ingredients
            }
            recipes_by_type[meal_type].append(recipe_data)
        
        print(f"Найдено рецептов: завтрак={len(recipes_by_type['breakfast'])}, обед={len(recipes_by_type['lunch'])}, ужин={len(recipes_by_type['dinner'])}")
        
        # Выбираем лучший рецепт для каждого приема пищи
        daily_menu = {}
        for meal_type in ['breakfast', 'lunch', 'dinner']:
            if recipes_by_type[meal_type]:
                # Сортируем рецепты по рейтингу и питательности
                best_recipe = self._select_best_recipe(recipes_by_type[meal_type], meal_type)
                daily_menu[meal_type] = best_recipe
            else:
                # Если нет рецептов этого типа, берем лучший из всех
                all_recipes = []
                for recipes in recipes_by_type.values():
                    all_recipes.extend(recipes)
                if all_recipes:
                    best_recipe = self._select_best_recipe(all_recipes, meal_type)
                    daily_menu[meal_type] = best_recipe
        
        return daily_menu
    
    def _select_best_recipe(self, recipes: list, meal_type: str) -> dict:
        """
        Выбирает лучший рецепт для типа приема пищи
        
        Args:
            recipes: список рецептов
            meal_type: тип приема пищи
            
        Returns:
            лучший рецепт
        """
        def score_recipe(recipe_data):
            recipe = recipe_data['recipe']
            nutrition = recipe_data['nutrition']
            
            # Базовый счет - рейтинг рецепта
            score = recipe['rating'] if recipe['rating'] > 0 else 2.5
            
            # Бонус за питательность (умеренный, не слишком много)
            nutrition_score = 0
            important_nutrients = ['Protein', 'Total Fat', 'Total Carbohydrate', 'Vitamin C', 'Iron', 'Calcium']
            
            for nutrient in important_nutrients:
                if nutrient in nutrition:
                    # Идеальное значение для приема пищи
                    target_percent = self.meal_nutrition_targets[meal_type] * 100
                    actual_percent = nutrition[nutrient]
                    
                    # Штраф за превышение и недостаток
                    if actual_percent <= target_percent:
                        nutrition_score += actual_percent / target_percent * 0.5
                    else:
                        # Штраф за превышение
                        excess = actual_percent - target_percent
                        nutrition_score += 0.5 - (excess / target_percent) * 0.3
            
            return score + nutrition_score
        
        # Сортируем по счету и возвращаем лучший
        scored_recipes = [(score_recipe(r), r) for r in recipes]
        scored_recipes.sort(key=lambda x: x[0], reverse=True)
        
        return scored_recipes[0][1]
    
    def format_daily_menu(self, daily_menu: dict) -> str:
        """
        Форматирует дневное меню для вывода
        
        Args:
            daily_menu: словарь с рецептами
            
        Returns:
            отформатированная строка
        """
        meal_names = {
            'breakfast': 'BREAKFAST',
            'lunch': 'LUNCH', 
            'dinner': 'DINNER'
        }
        
        output = []
        
        for meal_type in ['breakfast', 'lunch', 'dinner']:
            if meal_type in daily_menu:
                recipe_data = daily_menu[meal_type]
                recipe = recipe_data['recipe']
                nutrition = recipe_data['nutrition']
                ingredients = recipe_data['ingredients']
                
                output.append(meal_names[meal_type])
                output.append('-' * 21)
                output.append(f"{recipe['title'].strip()} (rating: {recipe['rating']})")
                output.append("Ingredients:")
                
                for ingredient in ingredients[:10]:  # Ограничиваем количество
                    output.append(f"- {ingredient}")
                
                output.append("Nutrients:")
                important_nutrients = ['Protein', 'Total Fat', 'Total Carbohydrate', 'Sodium', 'Iron', 'Vitamin C', 'Calcium']
                for nutrient in important_nutrients:
                    if nutrient in nutrition and nutrition[nutrient] > 0:
                        output.append(f"- {nutrient.lower()}: {nutrition[nutrient]:.0f}%")
                
                output.append(f"URL: {recipe['url']}")
                output.append("")
        
        return "\n".join(output)


if __name__ == '__main__':
    # Тестирование модуля
    print("=== ТЕСТИРОВАНИЕ МОДУЛЯ RECIPES.PY ===")
    
    app = NutritionistApp()
    
    # Тестовые ингредиенты
    test_ingredients = ['chicken', 'onion', 'garlic']
    
    print(f"\nТестируем с ингредиентами: {test_ingredients}")
    
    results = app.analyze_ingredients(test_ingredients)
    
    print(f"\nПредсказание рейтинга: {results['rating_prediction']}")
    print(f"Найденные ингредиенты: {results['found_ingredients']}")
    print(f"Питательность: найдено {len(results['nutrition_facts'])} ингредиентов")
    print(f"Похожие рецепты: найдено {len(results['similar_recipes'])} рецептов")
    
    # Тестирование генерации меню
    print("\n=== ТЕСТИРОВАНИЕ ГЕНЕРАЦИИ ДНЕВНОГО МЕНЮ ===")
    daily_menu = app.generate_daily_menu()
    print(daily_menu)
    
    # Генерация дневного меню
    menu_generator = MenuGenerator(app.nutrition_analyzer, app.recipe_finder)
    daily_menu = menu_generator.generate_daily_menu()
    
    print("\nСгенерированное дневное меню:")
    formatted_menu = menu_generator.format_daily_menu(daily_menu)
    print(formatted_menu)
