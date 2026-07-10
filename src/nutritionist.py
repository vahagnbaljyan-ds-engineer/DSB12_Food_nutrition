#!/usr/bin/env python3

import sys
import argparse
from recipes import RecipeRecommender

def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Nutritionist — предсказание рейтинга блюда по ингредиентам'
    )
    parser.add_argument(
        'ingredients',
        type=str,
        nargs='+',
        help='Список ингредиентов через пробел (например: milk honey jam)'
    )
    return parser.parse_args()

def format_nutrition_facts(ingredient, facts):
    if facts is None:
        return f"{ingredient}\n   Данные не найдены\n"
    
    lines = [f"{ingredient}"]
    for i, (nutrient, value) in enumerate(facts.items()):
        if i >= 5:
            lines.append(f"   ... и еще {len(facts) - 5} нутриентов")
            break
        lines.append(f"   {nutrient} - {value}% of Daily Value")
    return "\n".join(lines) + "\n"

def format_similar_recipes(recipes):
    if not recipes:
        return "   Похожих рецептов не найдено.\n"
    
    lines = []
    for i, recipe in enumerate(recipes, 1):
        lines.append(f"- {recipe['title']}, rating: {recipe['rating']}, URL:")
        lines.append(f"  {recipe['url']}")
    return "\n".join(lines) + "\n"

def main():
    args = parse_arguments()
    ingredients = args.ingredients
    
    try:
        recommender = RecipeRecommender()
        
        available_ingredients = set(recommender.ingredients)
        user_ingredients = set(ingredients)
        missing_ingredients = user_ingredients - available_ingredients
        
        if missing_ingredients:
            print("\n" + "="*60)
            print("ОШИБКА: НЕИЗВЕСТНЫЕ ИНГРЕДИЕНТЫ")
            print("="*60)
            print(f"Следующие ингредиенты отсутствуют в нашей базе данных:")
            for ing in sorted(missing_ingredients):
                print(f"  - {ing}")
            print("\nДоступные ингредиенты (примеры):")
            example_ingredients = sorted(list(available_ingredients))[:10]
            for ing in example_ingredients:
                print(f"  - {ing}")
            if len(available_ingredients) > 10:
                print(f"  ... и еще {len(available_ingredients) - 10} ингредиентов")
            print("\nПожалуйста, используйте только ингредиенты из списка выше.")
            sys.exit(1)
        
        rating_class = recommender.predict_rating(ingredients)
        
        if rating_class == 'bad':
            forecast_msg = "You might find it tasty, but in our opinion, it is a bad idea to have a dish with that list of ingredients."
        elif rating_class == 'so-so':
            forecast_msg = "This dish could be average. It's not bad, but not great either."
        else:
            forecast_msg = "This is a great combination! We think you will enjoy this dish."
        
        nutrition_facts = recommender.get_nutrition_facts(ingredients)
        similar_recipes = recommender.find_similar_recipes(ingredients, top_n=3)
        
        print("\n" + "="*60)
        print("I. OUR FORECAST")
        print("="*60)
        print(forecast_msg)
        
        print("\n" + "="*60)
        print("II. NUTRITION FACTS")
        print("="*60)
        for ing in ingredients:
            facts = nutrition_facts.get(ing)
            print(format_nutrition_facts(ing, facts))
        
        print("="*60)
        print("III. TOP-3 SIMILAR RECIPES:")
        print("="*60)
        print(format_similar_recipes(similar_recipes))
        
    except FileNotFoundError as e:
        print(f"\nОШИБКА: Не найден файл данных - {e}")
        print("Убедитесь, что все необходимые файлы находятся в папке data/")
        sys.exit(1)
    except Exception as e:
        print(f"\nНЕПРЕДВИДЕННАЯ ОШИБКА: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()

# python nutritionist.py saffron gin chile\ pepper
# python nutritionist.py bread avocado cheese garlic
# python nutritionist.py a b c garlic
# python nutritionist.py bread avocado cheese garlic
# python nutritionist.py bread avocado cheese garlic
# python nutritionist.py bread avocado cheese garlic saffron gin chile\ pepper banana vodka wok yogurt zucchini