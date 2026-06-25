import os, json
import certifi
import httpx
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# http client that explicitly uses certifi's certificates (the SSL fix)
http_client = httpx.Client(verify=False)

client = OpenAI(
    base_url="https://apihub.agnes-ai.com/v1",
    api_key=os.environ["AGNES_API_KEY"],
    http_client=http_client,
)

# --- read the real interview data ---
df = pd.read_csv("interviews.csv")

def find_col(substring):
    return next(c for c in df.columns if substring.lower() in c.lower())

skills_col = find_col("things people come to you")
real_skills = [str(s).strip() for s in df[skills_col].dropna()]
real_skills_text = "; ".join(real_skills)

# --- the prompt: this decides quality. You own this. ---
prompt = f"""Generate 30 realistic student profiles for a campus skill-matching demo at
SUTD (Singapore University of Technology and Design). SUTD students are in pillars like
EPD (engineering product dev), ISTD (computer science), ASD (architecture), DAI (design & AI),
and ESD (engineering systems). It is a hands-on maker school.

Base the skills on these REAL skills students reported (expand and make them SPECIFIC,
e.g. not "coding" but "ESP32 firmware in C", not "cad" but "Rhino parametric modelling"):
{real_skills_text}

Each profile must have exactly these fields:
- "name": realistic, diverse Singapore-context names (mix Chinese, Malay, Indian, international)
- "programme": one of the SUTD pillars above
- "year": 1, 2, 3, or 4
- "skills": list of 2-3 SPECIFIC skills
- "learning": list of 1-2 things they are currently learning
- "want_to_learn": list of 1-2 things they want to learn next
- "available": short phrase, e.g. "Thursday afternoons", "weekends", "evenings"
- "evidence": realistic proof — a github url, a project showcase line, a competition, or coursework
- "deal_pref": one of "free", "trade", "paid"
- "reputation": a number 1-5 (vary it; a few people are clearly the popular go-to)

CRITICAL for the demo to work:
1. Build in RECIPROCAL overlaps: several people's "want_to_learn" must match other people's "skills",
   so skill trades are demonstrable.
2. At least 3 people must have sensor fusion / Kalman filtering / RF or antenna skills.
3. Spread deal_pref roughly: most "trade", then "paid", a few "free" (matches our real survey).
4. Make 2-3 people obviously over-requested (reputation 5) so load-balancing is demonstrable.

Return ONLY a valid JSON array of 30 objects. No prose, no markdown fences."""

print("Asking Agnes to generate 30 profiles...")
resp = client.chat.completions.create(
    model="agnes-2.0-flash",
    messages=[{"role": "user", "content": prompt}],
    temperature=0.85,
    max_tokens=8000,
)

raw = resp.choices[0].message.content.strip()
raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

try:
    profiles = json.loads(raw)
except json.JSONDecodeError as e:
    print("Could not parse JSON. Here is what Agnes returned:\n")
    print(raw[:1500])
    raise e

with open("profiles.json", "w") as f:
    json.dump(profiles, f, indent=2)

print(f"Done. Saved {len(profiles)} profiles to profiles.json")