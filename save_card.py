import os, httpx, requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    base_url="https://apihub.agnes-ai.com/v1",
    api_key=os.environ["AGNES_API_KEY"],
    http_client=httpx.Client(verify=False),
)

prompt = ("A clean, modern flat-design collaboration card graphic, soft purple and white, "
          "minimal, no text. Two students connecting to share skills on a campus. Topic: "
          "Rhino parametric modelling skill swap. Friendly, professional, product-style illustration.")

result = client.images.generate(model="agnes-image-2.1-flash", prompt=prompt)
url = result.data[0].url
print("Generated:", url)

img = requests.get(url, verify=False).content
os.makedirs("static", exist_ok=True)
with open("static/chloe_card.png", "wb") as f:
    f.write(img)
print("Saved to static/chloe_card.png")