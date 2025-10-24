import os
import random
import replicate
import names
import csv
import requests
import time
import shutil
import json
import hashlib
from dotenv import load_dotenv
from datetime import datetime
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from controlnet_aux import OpenposeDetector
from PIL import Image, ImageDraw
import torch
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
use_local_model = False  # Using only Replicate for IP Adapter functionality


# וודא שחבילת skimage מותקנת
try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    print("מתקין חבילת skimage...")
    !pip install scikit-image
    from skimage.metrics import structural_similarity as ssim

# טעינת משתני הסביבה
load_dotenv()

# התחברות ל-Replicate API (גיבוי אם המודל המקומי לא עובד)
client = replicate.Client(api_token=os.getenv("REPLICATE_API_KEY"))

# תיקיית שמירה
base_folder = "Generated_Characters"
os.makedirs(base_folder, exist_ok=True)

# יצירת תיקייה לתמונות ייחוס
reference_dir = "reference_faces"
os.makedirs(reference_dir, exist_ok=True)

# רשימת סוגי לחיים
cheek_types = [
    "Chubby cheeks is full and round cheeks giving a youthful look.",
    "Hollow cheeks is sunken cheeks creating a gaunt or defined appearance.",
    "Rosy cheeks is naturally flushed cheeks with a reddish or pinkish tone.",
    "Freckled cheeks is cheeks covered with small brownish spots from sun exposure.",
    "High cheekbones is prominent cheekbones that enhance facial structure and definition.",
    "Low cheekbones is cheekbones positioned lower, giving a softer facial contour.",
    "Dimples is small indentations that appear when smiling or speaking.",
    "Sharp cheekbones is well-defined cheekbones giving a sculpted, angular look.",
    "Puffy cheeks is swollen or full-looking cheeks, often due to fat or fluid retention.",
    "Flat cheeks is minimal cheekbone projection, leading to a smooth facial profile.",
    "Sagging cheeks is loose skin on the cheeks, often due to aging or weight loss.",
    "Sunken cheeks is deeply set cheeks that create a hollow, gaunt appearance.",
    "Plump cheeks is naturally full cheeks, giving a healthy, youthful look.",
    "Angular cheeks is cheeks with sharp lines and edges, enhancing facial structure.",
    "Gaunt cheeks is thin, hollow cheeks that emphasize bone structure significantly.",
    "Pale cheeks is lacking natural color, often appearing white or washed out.",
    "Flushed cheeks is temporarily red or warm-looking cheeks due to heat or exertion.",
    "Firm cheeks is taut and tight skin on the cheeks, giving a youthful appearance.",
    "Wrinkled cheeks is skin with fine lines or deeper wrinkles, often from aging.",
    "Blotchy cheeks is uneven skin tone with red, irritated, or patchy areas.",
    "Scarred cheeks is cheeks with visible scars from acne, injury, or surgery.",
    "Hairy cheeks is cheeks with noticeable fine hair or peach fuzz.",
    "Oily cheeks is skin on the cheeks that appears shiny due to excess oil.",
    "Dry cheeks is skin that feels rough, flaky, or tight due to lack of moisture.",
    "Smooth cheeks is even-textured skin, free of blemishes, marks, or roughness.",
    "Pimpled cheeks is cheeks with acne, blemishes, or breakouts of various sizes.",
    "Bruised cheeks is dark or discolored spots from injury or impact.",
    "Pockmarked cheeks is small indentations or scars from past acne or skin conditions.",
    "Veiny cheeks is visible blood vessels or spider veins on the cheeks.",
    "Glowing cheeks is radiant, healthy-looking cheeks with a natural shine.",
    "Round cheeks is soft, circular cheeks giving a full and youthful look.",
    "Square cheeks is strong, angular cheekbones forming a boxy facial structure.",
    "Triangular cheeks is cheeks that taper toward the jaw, creating a triangular face.",
    "Heart-shaped cheeks is prominent upper cheeks that narrow down toward the chin.",
    "Peachy cheeks is smooth, slightly flushed cheeks with a soft glow.",
    "Bony cheeks is very little fat, making the cheekbones appear extremely defined.",
    "Asymmetrical cheeks is one cheek appears fuller or shaped differently than the other.",
    "Dewy cheeks is moisturized, radiant cheeks that look fresh and hydrated.",
    "Tight cheeks is firm skin with little to no sagging or wrinkles.",
    "Loose cheeks is skin that is slightly sagging or less firm due to age or weight loss.",
    "Dull cheeks is lack of vibrancy, appearing tired, dry, or pale.",
    "Elastic cheeks is skin with high elasticity, bouncing back quickly after stretching.",
    "Youthful cheeks is smooth, plump cheeks that contribute to a fresh appearance.",
    "Mature cheeks is skin showing signs of aging, such as wrinkles or volume loss.",
    "Tanned cheeks is sun-kissed, bronzed cheeks from sun exposure or tanning."
]

# מילון של גווני עור (זמין לכל הדמויות בכל גיל)
skin_tones = {
    "Porcelain": {
        "description": "Extremely fair skin with a tendency to redness, often with minimal pigmentation.",
        "rgb": (255, 239, 221),
        "hex": "#FFEFDD"
    },
    "Fair": {
        "description": "Slightly darker than porcelain, but still light with a tendency to burn easily in the sun.",
        "rgb": (255, 224, 189),
        "hex": "#FFE0BD"
    },
    "Light": {
        "description": "A balanced fair tone with warm or cool undertones, often with a natural hint of tan.",
        "rgb": (240, 200, 160),
        "hex": "#F0C8A0"
    },
    "Medium": {
        "description": "A well-balanced skin tone that tans easily but does not burn too quickly.",
        "rgb": (210, 170, 130),
        "hex": "#D2AA82"
    },
    "Olive": {
        "description": "A skin tone with a greenish-yellow undertone, commonly found in Mediterranean regions.",
        "rgb": (180, 142, 110),
        "hex": "#B48E6E"
    },
    "Tan": {
        "description": "A golden or bronze tone that develops with sun exposure.",
        "rgb": (165, 120, 90),
        "hex": "#A5785A"
    },
    "Caramel": {
        "description": "A warm, golden-brown tone with rich undertones.",
        "rgb": (145, 100, 70),
        "hex": "#916446"
    },
    "Bronze": {
        "description": "Darker than caramel, with a deep and rich brown shade.",
        "rgb": (120, 85, 60),
        "hex": "#78553C"
    },
    "Deep Brown": {
        "description": "A dark brown skin tone, ranging from deep chocolate to warm ebony.",
        "rgb": (100, 65, 45),
        "hex": "#64412D"
    },
    "Ebony": {
        "description": "The darkest skin tone, with rich undertones of blue, red, or deep purple.",
        "rgb": (70, 45, 30),
        "hex": "#462D1E"
    }
}

# הגדר את המשתנה ברמה גלובלית לפני הטעינה
use_local_model = False

# טען את המודל הבסיסי עם ControlNet
print("מנסה לטעון את המודל הבסיסי עם ControlNet...")
try:
    controlnet = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-openpose", torch_dtype=torch.float16)
    model_id = "stabilityai/stable-diffusion-2-1"
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        model_id, controlnet=controlnet, torch_dtype=torch.float16
    ).to("cuda")
    print("✅ המודל הראשי ו-ControlNet נטענו בהצלחה!")
    use_local_model = True
except Exception as e:
    print(f"שגיאה בטעינת המודל המקומי: {e}")
    print("ממשיך עם Replicate API.")
    use_local_model = False

# Unified Facial Expressions Prompts - shared across all age groups
facial_expressions = [
    "A woman with a subtle smile, conveying quiet contentment, soft lighting, and gentle background.",
    "A woman with a confident smirk, slightly raised eyebrow, exuding self-assurance and inner strength.",
    "A woman with a serene expression, gentle smile, relaxed features, conveying peace and tranquility.",
    "A woman with a wide grin, showing joy and excitement, bright colors and lively setting.",
    "A woman with a playful giggle, slight smile, squinted eyes, playful atmosphere and soft focus.",
    "A woman with an open-mouthed laugh, visible teeth, eyes closed in delight, vibrant and cheerful mood.",
    "A woman with a mischievous wink and smile, playful expression, warm colors enhancing her charm.",
    "A woman with a wide-eyed excited expression, raised eyebrows and a bright smile, conveying enthusiasm.",
    "A woman with a beaming face, radiant smile, sparkling eyes, set in a joyful, sunny environment.",
    "A woman with a dreamy expression, soft unfocused gaze, gentle smile, lost in pleasant thoughts.",
    "A woman with a victorious expression, proud posture, beaming smile, celebrating achievement and success.",
    "A woman with a joyful glow, warm expression, shining eyes filled with inner joy, softly lit surroundings.",
    "A woman showing relieved happiness, gentle smile with a slight sigh, evoking feelings of contentment.",
    "A woman with a blissful expression, peaceful smile, slightly closed eyes, exuding harmony in a serene atmosphere.",
    "A woman with a nostalgic gaze, slightly distant eyes, soft smile, reminiscing about fond memories.",
    "A woman with an adventurous look, wide bright eyes, excited smile, ready to explore new horizons.",
    "A thoughtful expression, with slightly raised eyebrows and lips pressed together, pondering a deep thought.",
    "Surprised face, wide-open eyes, mouth agape in shock, capturing a moment of astonishment.",
    "A woman with a grateful look, sincere smile, misty eyes, showing appreciation and heartfelt thanks.",
    "A woman with a resilient expression, determined eyes, subtle smile, showing strength after overcoming challenges.",
    "Sassy smirk, playful smile with one eyebrow raised, showing confidence and a cheeky attitude.",
    "A woman with a nurturing expression, warm empathetic eyes, gentle smile, radiating compassion and care.",
    "A woman with a determined face, focused eyes, set jaw, portraying unwavering resolve and purpose.",
    "A woman with a mysterious expression, subtle half-smile, enigmatic eyes that hold untold stories.",
    "Contemplative gaze, slight frown with furrowed brows, indicating deep reflection and serious thought.",
    "Angelic smile, eyes sparkling with joy, soft lighting highlighting the innocence and warmth of her expression.",
    "Excited face with sparkling eyes and a big smile, radiating pure enthusiasm and happiness.",
    "A woman with an intellectual look, thoughtfully furrowed brow, attentive eyes, engaged in deep contemplation.",
    "A woman with a flirtatious glance, playful eyes, suggestive smile, exuding charm and allure.",
    "A woman with a curious expression, slightly tilted head, interested gaze, eager to discover and learn.",
    "A woman with a peaceful expression, eyes closed, gentle smile, experiencing inner harmony and contentment.",
    "Bashful smile, shy demeanor with downcast eyes, showing sweet innocence and a hint of timidity.",
    "Candid laughter, hair blowing in the wind, genuinely capturing the joy of a fun and spontaneous moment.",
    "Pensive expression, softly furrowed brows with a slight smile, reflecting on cherished memories.",
    "Determined look, fierce gaze with a slightly set jaw, showcasing strength and resolve in the face of challenges."
]

# Age categories with unique features + more diverse backgrounds and outfits
age_categories = {
"18-20": {
    "body_type": [
        "Youthful and slender with natural energy and confidence.",
        "Petite and graceful with smooth lines and light movement.",
        "Fit and athletic with an energetic, carefree posture.",
        "Soft and balanced physique reflecting freshness and vitality.",
        "Slim figure with subtle curves and youthful charm.",
        "Delicate silhouette radiating innocence and enthusiasm.",
        "Gracefully proportioned with the glow of youth and confidence."
    ],
    "hairstyles": [
        "Long straight hair with natural shine",
        "Wavy hair with curtain bangs",
        "Loose ponytail with tendrils framing the face",
        "Messy bun with soft strands",
        "Braided half-up hairstyle",
        "Long curls with youthful bounce",
        "Shoulder-length waves with highlights",
        "Loose beach waves with natural texture",
        "Classic long hair with side part",
        "Textured layered haircut with bangs"
    ],
    "fashion": [
        "casual crop top with high-waisted jeans",
        "denim jacket over floral dress",
        "tank top with mini skirt and sneakers",
        "graphic tee with denim shorts",
        "hoodie with leggings and sneakers",
        "casual sundress with sandals",
        "off-shoulder blouse with slim jeans",
        "oversized shirt with pleated skirt",
        "light cardigan with crop jeans",
        "sporty outfit with running shoes"
    ],
    "backgrounds": [
        "college campus lawn under sunlight",
        "urban café with soft daylight",
        "park bench surrounded by greenery",
        "city crosswalk at golden hour",
        "shopping street with youthful crowd",
        "coastal boardwalk with sea breeze",
        "festival ground with colorful lights",
        "library study area with soft lighting",
        "university courtyard in spring",
        "trendy coffee shop with friends chatting"
    ]
},
"21-24": {
    "body_type": [
        "Fit and toned with youthful energy and natural curves.",
        "Graceful figure combining freshness with emerging confidence.",
        "Athletic silhouette reflecting active lifestyle and poise.",
        "Slim body with elegant proportions and modern style.",
        "Balanced and feminine, radiating self-assurance and ambition.",
        "Soft yet defined figure with expressive posture.",
        "Petite frame with bright and confident aura."
    ],
    "hairstyles": [
        "Loose waves with side part",
        "Polished straight hair with soft layers",
        "Long curls with volume",
        "Half-up hairstyle with ribbon tie",
        "Shoulder-length bob with texture",
        "High ponytail with light curls",
        "Beachy waves with balayage highlights",
        "Layered long hair with curtain bangs",
        "Messy bun with loose strands",
        "Wavy bob with middle part"
    ],
    "fashion": [
        "smart casual blouse with jeans and heels",
        "floral midi dress with sandals",
        "turtleneck with pleated skirt",
        "oversized blazer with shorts",
        "tank top with linen trousers",
        "denim jacket with mini dress",
        "silk camisole with wide-leg pants",
        "crop blazer with straight-leg jeans",
        "knit top with satin skirt",
        "chic monochrome outfit with sneakers"
    ],
    "backgrounds": [
        "downtown café during morning light",
        "art studio with creative setup",
        "coastal promenade at sunset",
        "city rooftop during golden hour",
        "college graduation scene",
        "boutique interior with soft lighting",
        "friends gathering at park",
        "street market with soft sunlight",
        "modern apartment balcony",
        "university library or coffee shop"
    ]
},
"25-28": {
    "body_type": [
        "Confident and balanced physique showing maturity and vitality.",
        "Toned and elegant silhouette reflecting self-awareness and style.",
        "Soft curves with natural feminine grace and confidence.",
        "Fit and modern, exuding independence and sophistication.",
        "Balanced figure with smooth posture and composure.",
        "Curvy yet refined, representing strength and ambition.",
        "Gracefully shaped with healthy and confident appearance."
    ],
    "hairstyles": [
        "Medium-length waves with balayage",
        "Straight hair with curtain bangs",
        "Soft curls with middle part",
        "Textured lob with soft layers",
        "Elegant ponytail with volume",
        "Loose bun with face-framing strands",
        "Sleek straight cut with shine",
        "Long layers with subtle highlights",
        "Wavy lob with side sweep",
        "Natural curls with polished finish"
    ],
    "fashion": [
        "blazer with silk blouse and jeans",
        "chic midi dress with heels",
        "formal jumpsuit with earrings",
        "smart-casual skirt and crop top combo",
        "knit dress with boots",
        "button-up shirt with tailored pants",
        "wrap dress with statement belt",
        "sleek black outfit with clutch",
        "trench coat with ankle boots",
        "high-waisted trousers with fitted top"
    ],
    "backgrounds": [
        "modern coworking space",
        "stylish café with indoor plants",
        "sunset terrace bar",
        "urban rooftop with city skyline",
        "fashion studio interior",
        "street-side restaurant in the evening",
        "park in spring bloom",
        "luxury apartment with window light",
        "art exhibition with modern decor",
        "seaside walkway at dusk"
    ]
},
"29-32": {
    "body_type": [
        "Confident, well-balanced figure exuding maturity and sophistication.",
        "Fit and healthy with graceful, confident movement.",
        "Curvy silhouette symbolizing elegance and poise.",
        "Slim and strong with a modern, professional aura.",
        "Refined and proportionate physique reflecting self-care.",
        "Balanced curves with polished demeanor.",
        "Elegant build blending strength and femininity."
    ],
    "hairstyles": [
        "Polished medium-length bob",
        "Soft waves with balayage highlights",
        "Straight hair with side part",
        "Low bun with smooth finish",
        "Layered long hair with shine",
        "Loose curls with subtle ombré",
        "Classic lob with clean edges",
        "Half-up twisted hairstyle",
        "Textured ponytail with volume",
        "Sleek long hair with blunt ends"
    ],
    "fashion": [
        "professional blazer with skirt",
        "elegant wrap dress with heels",
        "silk blouse with trousers",
        "tailored coat with handbag",
        "evening midi dress with clutch",
        "formal blouse with pencil skirt",
        "chic monochrome suit",
        "smart casual denim and blouse combo",
        "trench coat with boots",
        "satin top with high-waisted pants"
    ],
    "backgrounds": [
        "corporate office with glass windows",
        "city terrace during golden hour",
        "conference room setting",
        "modern kitchen interior",
        "art café downtown",
        "hotel lobby with marble floors",
        "urban skyline view",
        "rooftop bar during sunset",
        "business meeting environment",
        "fashion boutique interior"
    ]
},
"33-36": {
    "body_type": [
        "Elegant and composed with well-defined curves.",
        "Fit and graceful, showing balance between confidence and warmth.",
        "Slightly curvy silhouette radiating authority and charm.",
        "Healthy and balanced figure reflecting self-assurance.",
        "Refined physique with mature femininity.",
        "Slim and poised with professional confidence.",
        "Curvy yet sophisticated, blending style and strength."
    ],
    "hairstyles": [
        "Medium-length layered cut",
        "Smooth bob with highlights",
        "Soft curls with volume",
        "Polished long hair with waves",
        "Loose bun with side strands",
        "Straight shoulder-length hair with shine",
        "Feathered hairstyle with depth",
        "Classic low ponytail",
        "Modern lob with balayage",
        "Curly medium hair with side part"
    ],
    "fashion": [
        "chic office wear with heels",
        "midi wrap dress with belt",
        "silk blouse with wide-leg trousers",
        "professional suit with minimalist jewelry",
        "formal coat with pencil skirt",
        "elegant jumpsuit with heels",
        "knit dress with leather bag",
        "satin blouse with slim-fit pants",
        "evening outfit with subtle shimmer",
        "monochrome workwear with statement earrings"
    ],
    "backgrounds": [
        "modern office with natural lighting",
        "corporate meeting space",
        "high-end restaurant at night",
        "conference networking event",
        "sunlit balcony with view",
        "artistic café with minimal decor",
        "luxury hotel lounge",
        "garden patio during brunch",
        "evening rooftop view",
        "studio with professional lighting"
    ]
},
"37-40": {
    "body_type": [
        "Balanced and refined with confident elegance.",
        "Curvy and graceful, showing poise and authority.",
        "Slim yet strong, exuding self-assurance and composure.",
        "Well-proportioned figure representing maturity and grace.",
        "Fit and healthy with timeless charm.",
        "Full-bodied with confident energy and warmth.",
        "Graceful silhouette reflecting calm strength."
    ],
    "hairstyles": [
        "Classic shoulder-length waves",
        "Elegant bob with side part",
        "Loose curls with soft shine",
        "Straight medium hair with volume",
        "Low chignon with natural highlights",
        "Textured lob with subtle layers",
        "Polished long hair with middle part",
        "Feathered style for volume",
        "Soft curls with natural flow",
        "Short wavy cut with refined edges"
    ],
    "fashion": [
        "formal dress with pearl earrings",
        "tailored suit with heels",
        "silk blouse with pencil skirt",
        "cashmere sweater with trousers",
        "wrap dress with elegant accessories",
        "mid-length coat with handbag",
        "evening gown with minimal jewelry",
        "smart casual outfit with flats",
        "professional ensemble with scarf",
        "chic business-casual attire"
    ],
    "backgrounds": [
        "executive office with warm lighting",
        "luxury restaurant with modern decor",
        "garden terrace during late afternoon",
        "city street in golden sunlight",
        "corporate networking event",
        "modern kitchen with elegant setup",
        "conference venue with elegant tone",
        "hotel lobby with chandelier",
        "studio portrait with soft backdrop",
        "evening skyline terrace"
    ]
},
"41-45": {
        "body_type": [
            "Gracefully mature figure with soft curves and confident posture, exuding timeless charm and poise.",
            "Fit and toned body, reflecting a healthy, balanced lifestyle and strong inner confidence.",
            "Curvy and elegant, embracing her femininity and sophistication with self-assurance.",
            "Balanced physique with soft curves, radiating wisdom, confidence, and calm strength.",
            "Athletic build with defined arms and posture that reflects discipline and vitality.",
            "Full-figured with an aura of grace and authority, symbolizing empowerment and inner peace.",
            "Slender yet strong, with a natural elegance that comes from experience and self-acceptance.",
            "Well-proportioned silhouette that combines femininity with modern sophistication.",
            "Petite and graceful, moving with effortless confidence and refined style."
        ],
        "hairstyles": [
            "Polished Shoulder-Length Cut with Layers",
            "Soft Waves with Balayage Highlights",
            "Classic Chin-Length Bob",
            "Smooth Lob with Side Part",
            "Elegant French Twist",
            "Feathered Mid-Length Layers",
            "Straight and Sleek with Natural Shine",
            "Textured Pixie Cut",
            "Modern Shag with Curtain Bangs",
            "Loose Curls with Volume at the Roots",
            "Subtle Ombre Medium Hair",
            "Low Bun with Side-Swept Bangs",
            "Asymmetrical Lob with Light Curls",
            "Classic Long Layers with Soft Ends"
        ],
        "fashion": [
            "elegant sheath dress with pumps", "business formal with blazer and heels",
            "cashmere sweater with pleated skirt", "chic office attire with silk blouse",
            "luxurious trench coat with scarf", "evening gown with diamond earrings",
            "flowy midi dress with belt and heels", "smart-casual blazer with fitted jeans",
            "tailored jumpsuit with minimal accessories", "chic monochrome outfit with clutch",
            "timeless wrap dress with statement necklace", "satin blouse with high-waisted trousers",
            "wool coat with leather handbag", "classic cocktail dress with heels"
        ],
        "backgrounds": [
            "luxury restaurant with candlelight ambiance",
            "city terrace with night skyline view",
            "conference event with modern decor",
            "garden patio with tea table",
            "coastal promenade at golden hour",
            "modern living room with elegant furniture",
            "art exhibition with abstract paintings",
            "sunlit office with panoramic view",
            "vineyard during sunset",
            "boutique hotel lounge with vintage lighting"
        ]
    },
"46-50": {
        "body_type": [
            "Elegant and mature with balanced curves, symbolizing inner strength and refined beauty.",
            "Fit and confident, showing vitality and poise through graceful movement.",
            "Full-bodied with soft femininity, exuding self-assurance and calm elegance.",
            "Slim figure with toned posture, representing discipline and modern sophistication.",
            "Curvy silhouette reflecting natural confidence and warmth.",
            "Balanced and healthy physique, radiating contentment and inner peace.",
            "Well-maintained figure with timeless grace and subtle glamour."
        ],
        "hairstyles": [
            "Layered Shoulder-Length Hair with Subtle Volume",
            "Polished Lob with Soft Curls",
            "Classic Straight Bob with Side Part",
            "Elegant Chignon Bun",
            "Loose Waves with Face-Framing Layers",
            "Medium-Length Hair with Curtain Bangs",
            "Feathered Cut for Volume and Texture",
            "Modern French Bob with Side Sweep",
            "Sleek Ponytail with Soft Shine",
            "Low Updo with Loose Strands"
        ],
        "fashion": [
            "tailored blazer with trousers", "long satin dress with pearls",
            "silk blouse with pencil skirt", "elegant coat with ankle boots",
            "chic turtleneck with high-waisted pants", "evening gown with shawl",
            "simple sheath dress with statement jewelry", "smart-casual cardigan with jeans",
            "formal jumpsuit with gold accessories", "fitted blazer with tailored skirt",
            "classic trench coat with leather gloves", "flowy chiffon dress with sandals"
        ],
        "backgrounds": [
            "art gallery opening night", "luxury spa with candlelit atmosphere",
            "sunset terrace overlooking the ocean", "modern office with glass walls",
            "high-end boutique interior", "garden café with soft sunlight",
            "seaside pier during evening glow", "villa balcony with ocean breeze",
            "conference event with elegant lighting", "evening street café in Paris"
        ]
    },
"51-55": {
        "body_type": [
            "Refined and confident with gentle curves, representing poise and grace.",
            "Fit and elegant, maintaining vitality through a balanced lifestyle.",
            "Softly rounded figure with timeless charm and kindness in her presence.",
            "Slim silhouette with elegant lines and dignified confidence.",
            "Curvy body that embraces maturity, beauty, and strength with pride.",
            "Balanced and healthy, showing serenity and inner radiance.",
            "Full-bodied with warmth and natural beauty, embodying authenticity."
        ],
        "hairstyles": [
            "Short Layered Bob with Volume",
            "Classic Pixie Cut with Texture",
            "Shoulder-Length Soft Curls",
            "Straight Medium Cut with Side Bangs",
            "Elegant Low Bun with Loose Strands",
            "Feathered Short Layers with Natural Shine",
            "Soft Waves with Subtle Highlights",
            "Polished Mid-Length Cut with Side Part",
            "Chic Tapered Pixie with Fringe",
            "Classic Lob with Gentle Curl"
        ],
        "fashion": [
            "elegant midi dress with pearls", "long cardigan with tailored trousers",
            "silk scarf with cashmere sweater", "classy formal gown with jewelry",
            "chic blouse with wide-leg pants", "professional coat with handbag",
            "refined wrap dress with heels", "flowy long skirt with fitted top",
            "tailored jacket with A-line skirt", "evening outfit with minimal gold accents",
            "vintage-inspired dress with shawl", "comfortable yet elegant travel outfit"
        ],
        "backgrounds": [
            "garden brunch with sunlight filtering through trees",
            "sunset view at a rooftop terrace",
            "library with antique books and warm lighting",
            "luxury cruise deck with sea view",
            "elegant tea room with classical decor",
            "quiet countryside vineyard",
            "modern art gallery exhibition",
            "exclusive spa resort interior",
            "private balcony overlooking city lights",
            "luxury boutique with designer fashion"
        ]
    },
"56-60": {
        "body_type": [
            "Elegant and graceful with soft curves, radiating warmth and wisdom.",
            "Slender figure with dignified posture and timeless style.",
            "Curvy and full-bodied, embracing maturity with poise and confidence.",
            "Balanced physique with natural aging beauty and refined confidence.",
            "Gracefully rounded form exuding comfort, calm, and charm.",
            "Fit and healthy, showing vitality and self-care through lifestyle.",
            "Soft and warm silhouette that represents life experience and serenity."
        ],
        "hairstyles": [
            "Short Silver Pixie Cut",
            "Chin-Length Bob with Soft Curls",
            "Elegant Shoulder-Length Hair with Natural Gray",
            "Swept-Back Short Cut with Volume",
            "Classic Soft Waves with Gray Blending",
            "Polished Short Layers with Shine",
            "Natural White Hair in Loose Bun",
            "Feathered Cut for Soft Framing",
            "Straight Gray Lob with Smooth Finish",
            "Short Textured Cut with Volume at Crown"
        ],
        "fashion": [
            "elegant long coat with scarf", "refined knit dress with belt",
            "silk blouse with tailored slacks", "evening outfit with subtle jewelry",
            "classic cardigan with pearls", "flowy linen dress with sandals",
            "sophisticated coat with brooch", "comfortable chic outfit with flats",
            "formal dinner dress with shawl", "luxury blazer with silk scarf",
            "vintage-inspired gown with lace", "travel-friendly smart casual attire"
        ],
        "backgrounds": [
            "peaceful garden during golden hour",
            "luxury villa patio with ocean view",
            "evening concert hall with chandeliers",
            "private yacht at sunset",
            "quiet reading room with large windows",
            "scenic countryside estate",
            "museum gallery with classical art",
            "mountain retreat with soft sunlight",
            "city balcony with skyline view",
            "art café with relaxed atmosphere"
        ]
    }


}

# Shot type definitions
shot_types = {
    "wide_shots": [
        "Full-body shot, entire figure visible",
        "Full-body shot from 2 meters away",
        "Wide-angle full-body shot from 4 meters away",
        "Full-body shot at eye level"
    ],
    "close_shots": [
        "Close full-body shot from 2 meters away",
        "Close-up full-body shot from 1.5 meters away",
        "Close-up profile shot highlighting features"
    ],
    "dynamic_shots": [
        "Dynamic action shot from below",
        "Engaging action shot",
        "Fashion runway-inspired shot"
    ],
    "artistic_shots": [
        "Artistic soft-focus full-body shot",
        "Over-the-shoulder shot",
        "Stunning profile shot"
    ],
    "environmental_shots": [
        "Urban street scene capturing",
        "Nature-integrated portrait",
        "Industrial or architectural background"
    ],
    "experimental_shots": [
        "Surreal composition with abstract elements",
        "High-contrast lighting shot",
        "Mixed media-inspired shot"
    ],
    "lifestyle_shots": [
        "Candid lifestyle shot in a cozy interior",
        "Professional workspace portrait",
        "Leisure activity portrait"
    ]
}

# מחלקת ReferenceFaces - מערכת למניעת כפילויות של דמויות - מתוקנת
# מחלקת ReferenceFaces - מערכת למניעת כפילויות של דמויות - גרסת OpenCV
class ReferenceFaces:
    def __init__(self, reference_dir="reference_faces"):
        """
        אתחול מערכת ההשוואה לפנים המשתמשת ב-OpenCV

        Args:
            reference_dir: תיקייה לשמירת תמונות ייחוס
        """
        # מציין אם זיהוי פנים פעיל - ברירת מחדל היא True
        self.face_recognition_enabled = True

        # וודא שהתיקייה קיימת
        self.reference_dir = reference_dir
        os.makedirs(reference_dir, exist_ok=True)

        # מאגר תמונות ייחוס
        self.face_images = []
        self.face_names = []

        # טען את OpenCV ואתחל מזהה פנים
        try:
            import cv2
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            if self.face_cascade.empty():
                print("⚠️ לא הצלחנו לטעון את מזהה הפנים. זיהוי פנים מושבת.")
                self.face_recognition_enabled = False
        except Exception as e:
            print(f"⚠️ שגיאה באתחול OpenCV: {str(e)}. זיהוי פנים מושבת.")
            self.face_recognition_enabled = False

        # טען תמונות קיימות
        self._load_existing_references()

        # סף דמיון - מתחת לסף זה התמונות ייחשבו דומות מדי
        self.similarity_threshold = 0.6  # הגדלת הסף כדי להקל על קבלת תמונות

    def _load_existing_references(self):
        """טוען תמונות ייחוס קיימות מהתיקייה"""
        if not os.path.exists(self.reference_dir):
            return

        for filename in os.listdir(self.reference_dir):
            if filename.endswith(('.jpg', '.jpeg', '.png', '.webp')):
                try:
                    file_path = os.path.join(self.reference_dir, filename)
                    # פשוט הוסף את הנתיב לרשימה
                    self.face_images.append(file_path)
                    self.face_names.append(filename.split('.')[0])
                    print(f"נטענה תמונת ייחוס: {filename}")
                except Exception as e:
                    print(f"שגיאה בטעינת {filename}: {str(e)}")

        print(f"נטענו {len(self.face_images)} תמונות ייחוס")

        # השבת זיהוי פנים אם אין תמונות ייחוס
        if len(self.face_images) == 0:
            print("⚠️ אין תמונות ייחוס זמינות. זיהוי פנים מושבת.")
            self.face_recognition_enabled = False

    def is_similar_to_references(self, new_image_path, show_comparison=False):
        """
        בודק אם תמונה חדשה דומה מדי לאחת מתמונות הייחוס, עם דגש על הפנים
        """
        # אם זיהוי פנים מושבת או אין תמונות ייחוס, תמיד החזר שהתמונה טובה (לא דומה)
        if not self.face_recognition_enabled or not self.face_images:
            return False, None, 0

        try:
            import cv2
            from skimage.metrics import structural_similarity as ssim

            # טען את התמונה החדשה
            new_img = cv2.imread(new_image_path)
            if new_img is None:
                print(f"שגיאה בפתיחת התמונה {new_image_path}")
                return False, None, 0

            # זהה פנים בתמונה החדשה
            new_gray = cv2.cvtColor(new_img, cv2.COLOR_BGR2GRAY)
            new_faces = self.face_cascade.detectMultiScale(new_gray, 1.1, 4)

            # אם אין פנים בתמונה, השתמש בכל התמונה
            if len(new_faces) == 0:
                new_face_img = cv2.resize(new_img, (256, 256))
            else:
                # קח את הפנים הראשונות שזוהו
                x, y, w, h = new_faces[0]
                # הרחב מעט את האזור כדי לכלול את כל הפנים
                x = max(0, x - int(w * 0.2))
                y = max(0, y - int(h * 0.2))
                w = min(new_img.shape[1] - x, w + int(w * 0.4))
                h = min(new_img.shape[0] - y, h + int(h * 0.4))
                new_face_img = new_img[y:y+h, x:x+w]
                new_face_img = cv2.resize(new_face_img, (256, 256))

            # המר לאפור את תמונת הפנים
            new_face_gray = cv2.cvtColor(new_face_img, cv2.COLOR_BGR2GRAY)

            # השווה לכל התמונות בתיקיית הייחוס
            max_similarity = 0
            most_similar_idx = -1

            for i, ref_path in enumerate(self.face_images):
                # טען תמונת ייחוס
                ref_img = cv2.imread(ref_path)
                if ref_img is None:
                    continue

                # זהה פנים בתמונת הייחוס
                ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
                ref_faces = self.face_cascade.detectMultiScale(ref_gray, 1.1, 4)

                # אם אין פנים בתמונה, השתמש בכל התמונה
                if len(ref_faces) == 0:
                    ref_face_img = cv2.resize(ref_img, (256, 256))
                else:
                    # קח את הפנים הראשונות שזוהו
                    x, y, w, h = ref_faces[0]
                    # הרחב מעט את האזור
                    x = max(0, x - int(w * 0.2))
                    y = max(0, y - int(h * 0.2))
                    w = min(ref_img.shape[1] - x, w + int(w * 0.4))
                    h = min(ref_img.shape[0] - y, h + int(h * 0.4))
                    ref_face_img = ref_img[y:y+h, x:x+w]
                    ref_face_img = cv2.resize(ref_face_img, (256, 256))

                # המר לאפור את תמונת הפנים
                ref_face_gray = cv2.cvtColor(ref_face_img, cv2.COLOR_BGR2GRAY)

                # חשב דמיון מבני על אזור הפנים בלבד
                similarity = ssim(new_face_gray, ref_face_gray)

                if similarity > max_similarity:
                    max_similarity = similarity
                    most_similar_idx = i

            # קבע אם יש דמיון מובהק
            is_similar = max_similarity > self.similarity_threshold

            if show_comparison and most_similar_idx >= 0:
                # הצג השוואה חזותית
                plt.figure(figsize=(12, 5))

                plt.subplot(1, 2, 1)
                plt.imshow(cv2.cvtColor(new_img, cv2.COLOR_BGR2RGB))
                plt.title("תמונה חדשה")
                plt.axis('off')

                plt.subplot(1, 2, 2)
                most_similar_img = cv2.imread(self.face_images[most_similar_idx])
                plt.imshow(cv2.cvtColor(most_similar_img, cv2.COLOR_BGR2RGB))
                plt.title(f"התמונה הדומה ביותר: {self.face_names[most_similar_idx]}\nציון דמיון: {max_similarity:.2f}")
                plt.axis('off')

                plt.tight_layout()
                plt.show()

            return (
                is_similar,
                self.face_names[most_similar_idx] if most_similar_idx >= 0 else None,
                max_similarity
            )

        except Exception as e:
            print(f"שגיאה בהשוואת תמונות: {str(e)}")
            self.face_recognition_enabled = False  # השבת זיהוי פנים במקרה של שגיאה
            return False, None, 0

    def add_generated_image_to_references(self, image_path, name=None):
        """
        מוסיף תמונה שנוצרה לתמונות הייחוס (אם רוצים למנוע הופעה חוזרת)

        Args:
            image_path: נתיב לתמונה
            name: שם אופציונלי (ברירת מחדל: שם הקובץ)
        """
        # אם זיהוי פנים מושבת, לא מוסיפים לרשימת הייחוס
        if not self.face_recognition_enabled:
            return False

        if not os.path.exists(image_path):
            print(f"תמונה {image_path} לא קיימת")
            return False

        try:
            # קבע שם
            if name is None:
                name = os.path.basename(image_path).split('.')[0]

            # העתק את התמונה לתיקיית הייחוס
            dest_path = os.path.join(self.reference_dir, f"{name}.jpg")
            import cv2
            img = cv2.imread(image_path)
            if img is None:
                print(f"שגיאה בפתיחת התמונה {image_path}")
                return False

            cv2.imwrite(dest_path, img)

            # הוסף לרשימת התמונות
            self.face_images.append(dest_path)
            self.face_names.append(name)
            print(f"תמונה {name} נוספה לתמונות הייחוס")
            return True

        except Exception as e:
            print(f"שגיאה בהוספת תמונה לייחוס: {str(e)}")
            return False
# פונקציה חדשה לבחירת 4 התמונות הדומות ביותר
def select_most_similar_images(image_paths, output_folder):
    """
    בוחרת את 4 התמונות הדומות ביותר מתוך רשימת תמונות נתונה

    Args:
        image_paths: רשימת נתיבים לתמונות
        output_folder: תיקיית היעד לשמירת התמונות הנבחרות

    Returns:
        רשימת נתיבים של 4 התמונות הדומות ביותר
    """
    if len(image_paths) <= 4:
        return image_paths  # אם יש 4 תמונות או פחות, החזר את כולן

    # וודא שהתיקייה קיימת
    os.makedirs(output_folder, exist_ok=True)

    # יצירת מטריצת דמיון
    similarity_matrix = []

    try:
        # טען את כל התמונות
        images = []
        for path in image_paths:
            if os.path.exists(path):
                img = Image.open(path).convert('RGB').resize((128, 128))  # שינוי גודל לעיבוד מהיר
                images.append(np.array(img))
            else:
                print(f"אזהרה: התמונה {path} לא קיימת")
                images.append(None)

        # חשב דמיון בין כל זוג תמונות
        for i, img1_array in enumerate(images):
            row = []
            for j, img2_array in enumerate(images):
                if img1_array is None or img2_array is None:
                    row.append(0)  # אם אחת התמונות חסרה, אין דמיון
                    continue

                if i == j:
                    row.append(1)  # תמונה תמיד דומה לעצמה
                    continue

                # חישוב דמיון באמצעות MSE (ערך נמוך = דמיון גבוה)
                mse = np.mean((img1_array - img2_array) ** 2)
                # המר ל-[0,1] כאשר 1 = דמיון מלא
                similarity = 1 / (1 + mse/10000)
                row.append(similarity)
            similarity_matrix.append(row)

        # חשב ציון דמיון כולל לכל תמונה (סכום הדמיון לכל התמונות האחרות)
        total_similarity = [sum(row) for row in similarity_matrix]

        # מצא את האינדקסים של 4 התמונות עם ציון הדמיון הגבוה ביותר
        top_indices = sorted(range(len(total_similarity)), key=lambda i: total_similarity[i], reverse=True)[:4]

        # העתק את התמונות הנבחרות לתיקיית היעד
        selected_paths = []
        for i, idx in enumerate(top_indices):
            if idx < len(image_paths) and os.path.exists(image_paths[idx]):
                output_path = os.path.join(output_folder, f"similar_{i+1}.jpg")
                shutil.copy(image_paths[idx], output_path)
                selected_paths.append(output_path)
                print(f"נבחרה תמונה {i+1}: {image_paths[idx]} (ציון דמיון: {total_similarity[idx]:.2f})")

        return selected_paths

    except Exception as e:
        print(f"שגיאה בבחירת התמונות הדומות: {e}")
        # במקרה של שגיאה, החזר את 4 התמונות הראשונות או פחות
        return image_paths[:min(4, len(image_paths))]

# פונקציית עזר לקיצור פרומפטים - מתוקנת
def create_shortened_prompt(age_group, skin_tone, skin_hex, cheek_type, hairstyle, facial_expression, fashion, background, shot_type, base_seed):
    """יוצר פרומפט מקוצר שמתאים למגבלת האורך של המודל"""

    # חילוץ המשפט הראשון בלבד מכל תיאור ארוך
    cheek_type_short = cheek_type.split(" is ")[0] if " is " in cheek_type else cheek_type.split(".")[0]
    facial_expression_short = facial_expression.split(",")[0] if "," in facial_expression else facial_expression
    shot_type_short = shot_type.split(",")[0] if "," in shot_type else shot_type
    hairstyle_short = hairstyle.split(" is ")[0] if " is " in hairstyle else hairstyle.split(".")[0]

    # פרומפט מקוצר משמעותית
    prompt = (
        f"{age_group} woman, {skin_tone} skin, "
        f"{cheek_type_short}, {fashion}, {background}, "
        f"{shot_type_short}, {facial_expression_short}, {hairstyle_short}, "
        f"seed:{base_seed}."
    )

    # נאגטיב פרומפט פשוט
    negative_prompt = "ugly, deformed, blurry, extra limbs"

    return prompt, negative_prompt

# Function to save character data to CSV
def save_character_data(character_name, age, age_group, body_type, skin_tone, skin_desc, cheek_type, facial_expressions_used, fashions, backgrounds, image_paths):
    file_exists = os.path.isfile("character_data.csv")
    with open("character_data.csv", mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Name", "Age", "Age Group", "Body Type", "Skin Tone", "Skin Description", "Cheek Type", "Facial Expressions", "Fashions", "Backgrounds", "Image Paths"])
        writer.writerow([character_name, age, age_group, body_type, skin_tone, skin_desc, cheek_type, ", ".join(facial_expressions_used), ", ".join(fashions), ", ".join(backgrounds), ", ".join(image_paths)])

# פונקציה ליצירת מפת תנוחה רנדומלית
def generate_pose_map(image_size=(768, 768)):
    """
    יוצר מפת פוזה בגודל 768x768 בפורמט המתאים ל-ControlNet
    """
    img = Image.new("RGB", image_size, (0, 0, 0))
    draw = ImageDraw.Draw(img)

    scale_x = image_size[0] / 512
    scale_y = image_size[1] / 512

    def scale(coord):
        return (int(coord[0] * scale_x), int(coord[1] * scale_y))

    # ראש
    draw.ellipse(scale((230, 60)) + scale((280, 110)), outline=(255, 255, 255), width=4)

    # גוף
    draw.line([scale((255, 110)), scale((255, 280))], fill=(255, 255, 255), width=4)

    # ידיים
    draw.line([scale((255, 140)), scale((200, 200))], fill=(255, 255, 255), width=4)
    draw.line([scale((255, 140)), scale((310, 200))], fill=(255, 255, 255), width=4)

    # רגליים
    draw.line([scale((255, 280)), scale((220, 380))], fill=(255, 255, 255), width=4)
    draw.line([scale((255, 280)), scale((290, 380))], fill=(255, 255, 255), width=4)

    return img


# החלף את פונקציית generate_image_with_local_model - מתוקנת
def generate_image_with_local_model(prompt, negative_prompt, image_seed, output_path, control_image=None):
    try:
        if not use_local_model:
            return False

        generator = torch.Generator("cuda").manual_seed(image_seed)

        if control_image is not None:
            control_image = control_image.resize((768, 768))  # תיקון כאן לגודל נכון

        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=control_image,
            guidance_scale=7.5,
            num_inference_steps=20,
            generator=generator
        ).images[0]

        image.save(output_path)
        print(f"✅ התמונה נוצרה בהצלחה: {output_path}")
        return True

    except Exception as e:
        print(f"❌ שגיאה ביצירת התמונה עם המודל המקומי: {e}")
        return False


# הפונקציה המשופרת ליצירת דמות עם בדיקת דמיון
def generate_and_save_character_with_face_check():
    global use_local_model

    """פונקציה המשלבת בדיקת דמיון פנים בתהליך יצירת הדמות"""
    character_name = names.get_first_name(gender='female')
    age = random.randint(18, 40)

    # קבע קבוצת גיל
    if 18 <= age <= 22:
        category = "18-22"
    elif 23 <= age <= 35:
        category = "23-35"
    else:
        category = "36-40"

    # בחר גוון עור אקראי
    skin_tone_name = random.choice(list(skin_tones.keys()))
    skin_tone_data = skin_tones[skin_tone_name]
    skin_desc = skin_tone_data["description"]
    skin_hex = skin_tone_data["hex"]

    # בחר סוג לחיים אקראי
    cheek_type = random.choice(cheek_types)

    # קבל תכונות המתאימות לגיל
    age_group = category
    body_types = age_categories[category]["body_type"]
    body_type = random.choice(body_types)
    fashions = random.sample(age_categories[category]["fashion"], min(10, len(age_categories[category]["fashion"])))
    backgrounds = random.sample(age_categories[category]["backgrounds"], min(10, len(age_categories[category]["backgrounds"])))


    # בחר סוגי צילום מגוונים (אחד מכל קטגוריה)
    selected_shot_types = [
        random.choice(shot_types["wide_shots"]),
        random.choice(shot_types["close_shots"]),
        random.choice(shot_types["dynamic_shots"]),
        random.choice(shot_types["artistic_shots"])
    ]
    random.shuffle(selected_shot_types)

    # צור תיקייה לדמות
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    character_folder = os.path.join(base_folder, f"{character_name}_{timestamp}")
    os.makedirs(character_folder, exist_ok=True)

    # תיקייה לתמונות הדומות
    similar_folder = os.path.join(character_folder, "similar_images")
    os.makedirs(similar_folder, exist_ok=True)

    print(f"\n✅ יוצר דמות: {character_name} (גיל: {age})")

    # צור סיד ייחודי לדמות זו
    base_seed = random.randint(10000, 99999) + int(time.time()) % 10000
    image_paths = []  # אתחל רשימה לשמירת נתיבי התמונות
    facial_expressions_used = []

    # בחר תסרוקת אחת לכל הדמות
    hairstyle = random.choice(age_categories[category]["hairstyles"])

    # שמור מידע על הדמות לקובץ טקסט בתיקיית הדמות
    character_info_path = os.path.join(character_folder, "character_info.txt")
    with open(character_info_path, 'w', encoding='utf-8') as info_file:
        info_file.write(f"שם: {character_name}\n")
        info_file.write(f"גיל: {age}\n")
        info_file.write(f"קבוצת גיל: {age_group}\n")
        info_file.write(f"מבנה גוף: {body_type}\n")
        info_file.write(f"גוון עור: {skin_tone_name}\n")
        info_file.write(f"תיאור העור: {skin_desc}\n")
        info_file.write(f"סוג לחיים: {cheek_type}\n")
        info_file.write(f"תסרוקת: {hairstyle}\n\n")
        info_file.write("פרטי תמונה:\n")

    # צור מפת Pose רנדומלית
    pose_image = generate_pose_map()
    pose_image_path = os.path.join(character_folder, "pose_map.png")
    pose_image.save(pose_image_path)
    print("✅ מפת Pose רנדומלית נוצרה בהצלחה!")

    # דגל המציין אם לפחות תמונה אחת נוצרה בהצלחה
    at_least_one_image_created = False

    # מונה ניסיונות כולל
    total_attempts = 0
    max_attempts = 40  # הגדלת מספר הניסיונות הכולל

    # השבת את המודל המקומי אם יש בעיות קודמות
    if "mat1 and mat2" in str(use_local_model):
        use_local_model = False
        print("⚠️ המודל המקומי הושבת עקב שגיאות מטריצות, משתמש רק ב-Replicate API.")

    # נסה ליצור 8 תמונות
    for i in range(10):
        background = backgrounds[i % len(backgrounds)]
        fashion = fashions[i % len(fashions)]
        shot_type = selected_shot_types[i % len(selected_shot_types)]

        # בחר הבעת פנים אקראית לכל תמונה
        facial_expression = random.choice(facial_expressions)
        facial_expressions_used.append(facial_expression)

        print(f"🎨 יוצר תמונה {i+1} עם רקע: {background}, לבוש: {fashion}...")

        # עדכן קובץ מידע עם פרטי התמונה הנוכחית
        with open(character_info_path, 'a', encoding='utf-8') as info_file:
            info_file.write(f"\nתמונה {i+1}:\n")
            info_file.write(f"  רקע: {background}\n")
            info_file.write(f"  לבוש: {fashion}\n")
            info_file.write(f"  סוג צילום: {shot_type}\n")
            info_file.write(f"  הבעת פנים: {facial_expression}\n")

        # צור סיד שונה לכל תמונה, אך שמור על קשר לסיד הבסיסי
        image_seed = base_seed + i  # שימוש בסיד עם תוספת קבועה לכל תמונה

        # יצירת פרומפט מקוצר למודל
        prompt, negative_prompt = create_shortened_prompt(
            age_group, skin_tone_name, skin_hex, cheek_type, hairstyle,
            facial_expression, fashion, background, shot_type, base_seed
        )

        # מספר ניסיונות מקסימלי לתמונה אחת
        attempts = 0
        max_attempts_per_image = 5  # הגדלת מספר הניסיונות לתמונה
        image_created = False

        while attempts < max_attempts_per_image and not image_created and total_attempts < max_attempts:
            image_path = os.path.join(character_folder, f"image_{i+1}_attempt_{attempts+1}.png")
            total_attempts += 1
            attempts += 1

            # נסה ליצור תמונה עם המודל המקומי אם הוא זמין
            success = False
            if use_local_model:
                success = generate_image_with_local_model(prompt, negative_prompt, image_seed, image_path, control_image=pose_image)

            # אם המודל המקומי נכשל או לא זמין, השתמש ב-Replicate API
            if not success:
                try:
                    # בדוק אם מפתח ה-API קיים
                    api_key = os.getenv("REPLICATE_API_KEY")
                    if not api_key:
                        print("❌ מפתח API של Replicate חסר או לא תקף")
                        break

                    # שינוי: הפחתת גודל התמונה לשיפור יציבות
                    output = client.run("stability-ai/stable-diffusion-3.5-large", input={
                        "prompt": prompt,
                        "width": 768,
                        "height": 768,  # שינוי גודל לריבוע להפחתת בעיות
                        "seed": image_seed,
                        "negative_prompt": negative_prompt
                    })

                    if output:
                        image_url = output
                        response = requests.get(image_url)
                        if response.status_code == 200:
                            with open(image_path, 'wb') as img_file:
                                img_file.write(response.content)

                            print(f"✅ תמונה נוצרה: {image_path}")
                            success = True
                        else:
                            print(f"❌ שגיאת HTTP {response.status_code} בהורדת התמונה")
                    else:
                        print("❌ שגיאה ביצירת תמונה: No output")
            

                except Exception as e:
                    print(f"❌ שגיאה ביצירת תמונה: {e}")
                    continue  # נסה שוב אם נכשל

            # בדוק אם התמונה שנוצרה דומה מדי לתמונות ייחוס (רק אם זיהוי פנים פעיל)
            if success and os.path.exists(image_path) and reference_faces.face_recognition_enabled:
                is_similar, similar_to, similarity_score = reference_faces.is_similar_to_references(image_path, show_comparison=False)

                if is_similar:
                    print(f"⚠️ התמונה שנוצרה דומה מדי לתמונת ייחוס: {similar_to} (דמיון: {similarity_score:.2f})")
                    # מחק את התמונה הדומה מדי ונסה שוב
                    if os.path.exists(image_path):
                        os.remove(image_path)
                    continue  # נסה שוב
                else:
                    # התמונה בסדר - שמור אותה כתמונה הסופית
                    final_image_path = os.path.join(character_folder, f"image_{i+1}.png")
                    if os.path.exists(image_path):
                        # העתק את התמונה לשם הסופי
                        shutil.copy(image_path, final_image_path)
                        image_paths.append(final_image_path)
                        image_created = True
                        at_least_one_image_created = True

                        # הוסף את התמונה לתמונות הייחוס למניעת כפילויות בעתיד
                        reference_faces.add_generated_image_to_references(
                            final_image_path,
                            name=f"{character_name}_img{i+1}"
                        )

                        print(f"✅ תמונה {i+1} נשמרה: {final_image_path}")
            # אם זיהוי פנים לא פעיל, פשוט שמור את התמונה
            elif success and os.path.exists(image_path):
                # התמונה בסדר - שמור אותה כתמונה הסופית
                final_image_path = os.path.join(character_folder, f"image_{i+1}.png")
                if os.path.exists(image_path):
                    # העתק את התמונה לשם הסופי
                    shutil.copy(image_path, final_image_path)
                    image_paths.append(final_image_path)
                    image_created = True
                    at_least_one_image_created = True
                    print(f"✅ תמונה {i+1} נשמרה: {final_image_path}")

            # שנה את הסיד אם נכשל
            image_seed += 1000  # שינוי משמעותי בסיד לתוצאה שונה

        # אם לא הצלחנו ליצור תמונה אחרי מספר ניסיונות, המשך לתמונה הבאה
        if not image_created:
            print(f"⚠️ לא הצלחנו ליצור תמונה {i+1} אחרי {attempts} ניסיונות, ממשיך הלאה...")

    # אם יש לפחות 4 תמונות, בחר את 4 התמונות הדומות ביותר
    if len(image_paths) >= 4:
        print("\n📊 בוחר את 4 התמונות הדומות ביותר...")
        similar_images = select_most_similar_images(image_paths, similar_folder)
        print(f"✅ נבחרו 4 התמונות הדומות ביותר בתיקייה: {similar_folder}")

        # הוסף מידע על התמונות הדומות לקובץ המידע
        with open(character_info_path, 'a', encoding='utf-8') as info_file:
            info_file.write("\n\nתמונות דומות שנבחרו:\n")
            for i, img_path in enumerate(similar_images):
                info_file.write(f"  תמונה דומה {i+1}: {img_path}\n")
    else:
        print(f"⚠️ נוצרו פחות מ-4 תמונות, לא ניתן לבחור תמונות דומות.")

    # שמור נתוני דמות ל-CSV
    if at_least_one_image_created:
        save_character_data(
            character_name, age, age_group, body_type, skin_tone_name, skin_desc,
            cheek_type, facial_expressions_used, fashions, backgrounds, image_paths
        )
        print(f"✅ {character_name} נשמרה בהצלחה עם {len(image_paths)} תמונות!")
    else:
        print(f"⚠️ לא הצלחנו ליצור אף תמונה עבור {character_name}.")
        # מחק את התיקייה אם לא נוצרו תמונות
        try:
            shutil.rmtree(character_folder)
            print(f"⚠️ התיקייה {character_folder} נמחקה.")
        except Exception as e:
            print(f"שגיאה במחיקת תיקייה: {e}")

    return at_least_one_image_created, image_paths

# יצירת אובייקט של מחלקת ReferenceFaces
reference_faces = ReferenceFaces()

# פונקציה ראשית להפעלת המערכת
def main():
    """פונקציה ראשית להפעלת המערכת - תמיד תיצור דמות אחת ללא שאלות אינטראקטיביות"""
    print("=" * 50)
    print("מערכת ליצירת דמויות")
    print("=" * 50)

    # יצירת דמות אחת בלבד
    print("\nיוצר דמות חדשה...")
    success, image_paths = generate_and_save_character_with_face_check()

    if not success:
        print("⚠️ נכשל ביצירת הדמות, מנסה שוב...")
        success, image_paths = generate_and_save_character_with_face_check()  # ניסיון נוסף

    if success:
        print("\n✅ תהליך היצירה הסתיים בהצלחה!")
    else:
        print("\n⚠️ תהליך היצירה נכשל.")

# הפעלת הקוד
# if __name__ == "__main__":
#     main()