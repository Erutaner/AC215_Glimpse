"""Tag labels as the processor stores them (short form of its concept list).
Kept in sync by hand with src/data-processor/app/concepts.py; the API only
needs the labels to explain matches."""

from __future__ import annotations

VOCABULARY_RAW = [
    "a beach", "the ocean", "a lake", "a river", "a waterfall", "a mountain", "snowy mountains", "a forest", "a desert",
    "a canyon", "a glacier", "a volcano", "rolling hills", "a meadow", "a field of flowers", "a vineyard", "a farm",
    "a city skyline", "a city street", "a busy street at night", "an alley", "a harbor", "a bridge", "a lighthouse",
    "a castle", "a church", "a temple", "a mosque", "a skyscraper", "an old town", "a market", "a train station",
    "an airport", "a highway", "a road through the countryside", "a tunnel", "a park", "a garden", "a cemetery",
    "a stadium", "a museum", "a library", "a classroom", "an office", "a hotel room", "a living room", "a kitchen",
    "a bedroom", "a bathroom", "a balcony", "a rooftop", "a swimming pool", "a hot spring", "a cave", "a cliff",
    "a pier", "a boardwalk", "a campsite", "a cabin in the woods", "a tent", "a national park", "a ski resort",
    "a tropical island", "a coral reef", "underwater", "a rice field", "a bamboo forest", "a cherry blossom tree",
    "autumn leaves", "a snowy street", "fog", "rain", "a storm", "a rainbow", "a sunset", "a sunrise", "the night sky",
    "stars and the milky way", "northern lights", "clouds", "a full moon",
    "a portrait of a person", "a selfie", "a group of friends", "a family", "a child", "a baby", "a couple",
    "a wedding", "a birthday party", "a concert", "a crowd", "people hiking", "people at a cafe", "a street performer",
    "a person running", "a person cycling", "a person skiing", "a person surfing", "a person swimming",
    "a person doing yoga", "a person working on a laptop", "a person reading a book", "a person cooking",
    "a dog", "a puppy", "a cat", "a kitten", "a bird", "a seagull", "an owl", "a horse", "a cow", "sheep", "a deer",
    "a fox", "a bear", "an elephant", "a giraffe", "a monkey", "a kangaroo", "a whale", "a dolphin", "fish",
    "a turtle", "a butterfly", "a bee on a flower", "a squirrel", "a rabbit", "a duck", "a swan", "a penguin",
    "food on a plate", "a dessert", "a cake", "ice cream", "pastries", "bread", "a pizza", "a burger", "sushi",
    "ramen", "noodles", "a salad", "a bowl of soup", "fruit", "vegetables", "a cup of coffee", "a latte", "tea",
    "a cocktail", "a glass of wine", "beer", "a restaurant table", "a picnic", "breakfast", "a barbecue",
    "a car", "a vintage car", "a motorcycle", "a bicycle", "a bus", "a train", "an airplane", "a boat", "a sailboat",
    "a kayak", "a ferris wheel", "a hot air balloon", "a flower", "roses", "sunflowers", "tulips", "a houseplant",
    "a bouquet", "a book", "a camera", "a guitar", "a piano", "a laptop", "a smartphone", "a watch", "sneakers",
    "a backpack", "a suitcase", "a passport", "a map", "a street sign", "graffiti", "a mural", "a statue",
    "a fountain", "a lantern", "fireworks", "a campfire", "a candle", "a christmas tree", "holiday lights",
    "a snowman", "a sandcastle", "a surfboard", "skis", "a tennis court", "a basketball court", "a soccer field",
    "a golf course",
    "black and white photography", "a close-up macro shot", "an aerial drone view", "a long exposure", "a reflection",
    "silhouettes", "a minimalist composition", "a texture", "architecture", "interior design",
    "a screenshot of a phone app", "a screenshot of a chat conversation", "a screenshot of a map",
    "a document with text", "a receipt", "a whiteboard with notes", "a presentation slide", "a chart or graph",
    "a meme", "a QR code",
]


def label(concept: str) -> str:
    for prefix in ("a photo of ", "an ", "a ", "the "):
        if concept.startswith(prefix):
            return concept[len(prefix):]
    return concept


VOCABULARY = [label(c) for c in VOCABULARY_RAW]
