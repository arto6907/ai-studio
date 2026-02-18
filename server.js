import express from "express";
import multer from "multer";
import sharp from "sharp";
import cors from "cors";

const app = express();
app.use(cors());
app.use(express.json());

const PORT = 3005;
const OLLAMA_URL = "http://localhost:11434";

const MODEL_VISION = "llava-phi3:latest"; 
const MODEL_TRANSLATOR = "gemma2:9b"; // <--- Grąžiname Gemma 2!

const upload = multer({ storage: multer.memoryStorage() });

// NAUJA: Pridėjome 'forceCpu' parametrą!
async function askOllama(model, prompt, images = null, format = null, forceCpu = false) {
  const payload = { 
    model, 
    prompt, 
    stream: false,
    options: { temperature: 0.1 } 
  };
  
  if (images) payload.images = images;
  if (format) payload.format = format;
  
  // MAGIJA: Jei forceCpu = true, modelis naudos tik RAM, o vaizdo plokštę paliks ramybėje!
  if (forceCpu) {
      payload.options.num_gpu = 0; 
  }

  const r = await fetch(`${OLLAMA_URL}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  
  const data = await r.json();
  if (data.error) throw new Error(`Ollama klaida (${model}): ${data.error}`);
  return data.response ? data.response.trim() : "";
}

app.post("/api/pipeline", upload.any(), async (req, res) => {
  try {
    const file = req.files?.[0];
    if (!file) return res.status(400).json({ ok: false, error: "Nėra nuotraukos" });

    console.log("--- Pradedama nauja analizė ---");

    const imgBuffer = await sharp(file.buffer).rotate().resize(500).jpeg().toBuffer();
    const imgBase64 = imgBuffer.toString("base64");

    // 1. VISION (Naudoja vaizdo plokštę)
    console.log(`1. 👀 ${MODEL_VISION} analizuoja vaizdą...`);
    const visionPrompt = "Describe the image simply: What is the main flower? What is its color? Is it in a vase or a box?";
    
    // Čia forceCpu = false (leidžiame naudoti vaizdo plokštę)
   const visionFacts = await askOllama(MODEL_VISION, visionPrompt, [imgBase64], null, true);
    console.log("👀 VISION MATO:\n", visionFacts);

    if (!visionFacts || visionFacts === "") {
        throw new Error("Vaizdo modelis negrąžino atsakymo.");
    }

    // 2. TRANSLATOR (Priverčiame naudoti CPU ir RAM)
    console.log(`2. ✍️ ${MODEL_TRANSLATOR} kuria lietuvišką kortelę (Saugus CPU režimas)...`);
    const translationPrompt = `
      Data from vision model: "${visionFacts}"
      
      You are a professional JSON generator. Translate the exact flower name and color from the data into Lithuanian.
      
      Construct a JSON object dynamically based on the translated facts:
      - "title": [Translated Color] [Translated Flower] - Elegancija
      - "facts.geles": Put the translated flower in "pavadinimas".
      - "facts.spalvos": Put the translated color in "spalva".
      - "facts.ipakavimas": Leave empty "" if the data says Vase. Write "Dovanų dėžutė" if Box.
      - "description": Write a short Lithuanian sentence about this specific bouquet.
      - "altText": A short alt text for the image in Lithuanian.

      EXAMPLE OUTPUT FORMAT (Do not copy these exact words, use the data!):
      {
        "title": "Raudonos Tulpės - Elegancija",
        "facts": {
          "geles": [{"pavadinimas": "Tulpės", "kiekis": "gausi puokštė"}],
          "spalvos": [{"spalva": "Raudona", "procentai": 100}],
          "ipakavimas": "Dovanų dėžutė"
        },
        "description": "Nuostabi raudonos tulpės puokštė.",
        "altText": "Raudonos tulpės dovanų dėžutėje"
      }
      
      Return ONLY the raw JSON for the new data.
    `;

    // Čia forceCpu = true (draudžiame liesti vaizdo plokštę!)
    const finalRaw = await askOllama(MODEL_TRANSLATOR, translationPrompt, null, "json", true);
    
    const jsonMatch = finalRaw.match(/\{[\s\S]*\}/);
    const finalData = JSON.parse(jsonMatch ? jsonMatch[0] : finalRaw);

    res.json({ ok: true, data: finalData });
    console.log("✅ Sėkmingai baigta!\n-------------------");

  } catch (e) {
    console.error("❌ KLAIDA:", e.message);
    res.status(500).json({ ok: false, error: e.message });
  }
});

app.listen(PORT, () => console.log(`🚀 Serveris veikia: http://localhost:${PORT}`));