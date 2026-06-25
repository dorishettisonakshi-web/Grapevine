import os, re, json, uuid
import httpx
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, UploadFile, File, Form
import base64

load_dotenv()
http_client = httpx.Client(verify=False)          # the SSL fix
client = OpenAI(
    base_url="https://apihub.agnes-ai.com/v1",
    api_key=os.environ["AGNES_API_KEY"],
    http_client=http_client,
)

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

with open("profiles.json") as f:
    PROFILES = json.load(f)

# ---------- helpers ----------
STOP = {"the", "and", "for", "with", "basic", "basics", "in", "of", "to", "a", "an"}

def keywords(text):
    return {w for w in re.findall(r"[a-zA-Z0-9+#]+", text.lower()) if len(w) > 2 and w not in STOP}

def skill_matches(query_kw, candidate):
    cand_kw = set()
    for s in candidate["skills"]:
        cand_kw |= keywords(s)
    return bool(query_kw & cand_kw)

def find_trade(requester_skills, candidate):
    # does this candidate want to learn something the requester can offer?
    for want in candidate.get("want_to_learn", []):
        for offer in requester_skills:
            if want.lower() in offer.lower() or offer.lower() in want.lower():
                return {"they_teach_you": candidate["skills"][0],
                        "you_teach_them": offer}
    return None

# ---------- /resolve ----------
class NeedRequest(BaseModel):
    text: str

@app.post("/resolve")
def resolve(req: NeedRequest):
    response = client.chat.completions.create(
        model="agnes-2.0-flash",
        messages=[
            {"role": "system", "content":
             "You resolve a student's vague request into a precise, matchable skill. "
             "Return ONLY JSON, no prose, no markdown fences: "
             '{"precise_skill": "...", "adjacent_skills": ["..."], '
             '"evidence_to_look_for": "...", "deal_type_likely": "free|trade|paid"}'},
            {"role": "user", "content": req.text},
        ],
        temperature=0.3,
    )
    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(raw)

# ---------- /match ----------
class MatchRequest(BaseModel):
    skill: str
    requester_name: str = ""
    requester_skills: list[str] = []

@app.post("/match")
def match(req: MatchRequest):
    qkw = keywords(req.skill)

    # 1. filter candidates by skill (exclude the requester themselves)
    shortlist = [p for p in PROFILES
                 if p["name"] != req.requester_name and skill_matches(qkw, p)]
    if len(shortlist) < 2:                      # fallback so Agnes always has options
        shortlist = [p for p in PROFILES if p["name"] != req.requester_name][:6]
    shortlist = shortlist[:6]

    # 2. detect reciprocal trades (deterministic, in code)
    trades = {p["name"]: find_trade(req.requester_skills, p) for p in shortlist}

    # 3. let Agnes rank + explain in a senior-student voice
    candidates_for_prompt = [
        {"name": p["name"], "skills": p["skills"], "year": p["year"],
         "available": p["available"], "evidence": p["evidence"],
         "reputation": p["reputation"], "has_trade": trades[p["name"]] is not None}
        for p in shortlist
    ]
    prompt = (
        f'A student needs help with: "{req.skill}". Here are candidates as JSON:\n'
        f"{json.dumps(candidates_for_prompt)}\n\n"
        "Rank the best 3. For each, write a 1-sentence reason in the warm, specific voice "
        "of a well-connected senior student, grounded in their actual skills/evidence. "
        "Never say 'X% match'. If a candidate has reputation 5 but a lower-reputation "
        "available candidate could also help, prefer surfacing the alternative and gently "
        "note the popular person is often busy. If has_trade is true, rank that candidate FIRST and hint at the possible swap. "
        'Return ONLY a JSON array: [{"name":"...","why":"...","format":"30-min pair session|async review"}]'
    )
    response = client.chat.completions.create(
        model="agnes-2.0-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
    )
    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    ranked = json.loads(raw)

    # 4. merge Agnes's ranking with the deterministic fields from the profiles
    by_name = {p["name"]: p for p in shortlist}
    results = []
    for r in ranked:
        p = by_name.get(r["name"])
        if not p:
            continue
        results.append({
            "name": p["name"],
            "why": r.get("why", ""),
            "format": r.get("format", "30-min pair session"),
            "deal_pref": p["deal_pref"],
            "available": p["available"],
            "evidence": p["evidence"],
            "proposed_trade": trades[p["name"]],   # null when there's no overlap
        })
    return {"skill": req.skill, "matches": results}

# ---------- /broker ----------
class BrokerRequest(BaseModel):
    requester_name: str
    candidate_name: str
    skill: str
    proposed_trade: dict | None = None

@app.post("/broker")
def broker(req: BrokerRequest):
    trade_line = ""
    if req.proposed_trade:
        trade_line = (
            f"There is a possible swap: {req.candidate_name} can teach "
            f"{req.proposed_trade['they_teach_you']}, and {req.requester_name} can offer "
            f"{req.proposed_trade['you_teach_them']} in return. Mention this naturally as an offer, "
            "not a demand, and make clear they can sort out the terms themselves."
        )
    prompt = (
        f"Write the first message {req.requester_name} sends to {req.candidate_name} on a campus "
        f"skill-sharing app. {req.requester_name} needs help with: {req.skill}. "
        f"{trade_line} "
        "Tone: warm, friendly, specific, like a real student wrote it — not corporate. "
        "Make the ask small and easy to say yes to. Under 60 words. "
        "Return ONLY the message text, no preamble, no quotation marks."
    )
    response = client.chat.completions.create(
        model="agnes-2.0-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return {"message": response.choices[0].message.content.strip()}

# ---------- /card ----------
@app.post("/card")
def card(req: BrokerRequest):
    trade_bit = ""
    if req.proposed_trade:
        trade_bit = (f" Skill swap: {req.candidate_name} teaches "
                     f"{req.proposed_trade['they_teach_you']}, {req.requester_name} teaches "
                     f"{req.proposed_trade['you_teach_them']}.")
    image_prompt = (
        f"Clean modern flat-design collaboration card, soft purple and white, minimal, no text. "
        f"Two students sharing skills on a campus. Topic: {req.skill}.{trade_bit} "
        f"Friendly, professional, product-style illustration."
    )

    # real Agnes image generation
    result = client.images.generate(model="agnes-image-2.1-flash", prompt=image_prompt)
    remote_url = result.data[0].url

    # try to download locally; if the network blocks the image host, use the saved fallback
    fname = f"gen_{uuid.uuid4().hex[:8]}.png"
    os.makedirs("static/generated", exist_ok=True)
    try:
        img_bytes = requests.get(remote_url, verify=False, timeout=15).content
        with open(f"static/generated/{fname}", "wb") as f:
            f.write(img_bytes)
        return {"type": "local", "value": f"/static/generated/{fname}"}
    except Exception as e:
        print("Image download blocked by network, using fallback:", e)
        return {"type": "local", "value": "/static/chloe_image.png"}
class DiagramRequest(BaseModel):
    need_text: str

class PassportRequest(BaseModel):
    name: str
    skills: list[str]

@app.post("/passport")
def passport(req: PassportRequest):
    skills_text = ", ".join(req.skills)
    image_prompt = (
        f"An abstract, wordless illustration representing these skills: {skills_text}. "
        f"Flat modern design, soft purple and indigo palette, symbolic motifs only, "
        f"NO text, NO words, NO letters. Clean, professional, like a profile banner background."
    )
    result = client.images.generate(model="agnes-image-2.1-flash", prompt=image_prompt)
    remote_url = result.data[0].url
    fname = f"passport_{uuid.uuid4().hex[:8]}.png"
    os.makedirs("static/generated", exist_ok=True)
    try:
        img_bytes = requests.get(remote_url, verify=False, timeout=15).content
        with open(f"static/generated/{fname}", "wb") as f:
            f.write(img_bytes)
        return {"type": "local", "value": f"/static/generated/{fname}"}
    except Exception as e:
        print("Passport download blocked, using fallback:", e)
        return {"type": "local", "value": "/static/passport_fallback.png"}
    
from fastapi import UploadFile, File, Form

import base64

@app.post("/transform")
async def transform(file: UploadFile = File(...), instruction: str = Form("Clean up and professionally render this sketch")):
    raw = await file.read()
    before_name = f"before_{uuid.uuid4().hex[:8]}.png"
    os.makedirs("static/generated", exist_ok=True)
    with open(f"static/generated/{before_name}", "wb") as f:
        f.write(raw)

    b64 = base64.b64encode(raw).decode("utf-8")
    data_uri = f"data:image/jpeg;base64,{b64}"

    try:
        # try image-to-image via the images endpoint with base64
        result = client.images.generate(
            model="agnes-image-2.0-flash",
            prompt=instruction,
            extra_body={"image": data_uri},
        )
        remote_url = result.data[0].url
        after_name = f"after_{uuid.uuid4().hex[:8]}.png"
        img_bytes = requests.get(remote_url, verify=False, timeout=20).content
        with open(f"static/generated/{after_name}", "wb") as f:
            f.write(img_bytes)
        return {"before": f"/static/generated/{before_name}",
                "after": f"/static/generated/{after_name}"}
    except Exception as e:
        print("Transform failed or blocked:", e)
        return {"before": f"/static/generated/{before_name}",
                "after": "/static/after_fallback.png"}



class MermaidRequest(BaseModel):
    need_text: str

@app.post("/mermaid")
def mermaid(req: MermaidRequest):
    prompt = (
        f"A student is stuck on this problem: \"{req.need_text}\". "
        "Create a clear diagram of the system or process involved, to help a helper understand it fast. "
        "Output ONLY valid Mermaid.js diagram code (flowchart or graph), no explanation, no markdown fences. "
        "Use short clear node labels. Keep it to 4-8 nodes. "
        "Start with 'flowchart TD' or 'graph TD'."
    )
    response = client.chat.completions.create(
        model="agnes-2.0-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    code = response.choices[0].message.content.strip()
    code = code.removeprefix("```mermaid").removeprefix("```").removesuffix("```").strip()
    return {"mermaid": code}

# ---------- serve the page ----------
@app.get("/")
def home():
    return FileResponse("static/index.html")