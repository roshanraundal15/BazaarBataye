# Bazaar Bataye

Helps farmers in Maharashtra decide when to sell. It forecasts crop prices by district, checks crop quality from a photo, and answers farming questions in Hindi, Marathi and English.

**Second place, Code The Cloud**, a national-level 24-hour hackathon by GDG Cloud Mumbai, June 2025.

![Bazaar Bataye](https://github.com/user-attachments/assets/b45ff909-21a6-4337-9858-aa3a2c36c8b3)

## What it does

**Price forecast** (`agri_predictor/`)
- Forecasts the price of a commodity in a chosen district with Prophet.
- Estimates profit from the farmer's investment and yield, and suggests hold or sell.
- Uses Gemini to explain the forecast in plain language.

![Price forecast](https://github.com/user-attachments/assets/782f72ca-f2de-4608-a9d0-4b492a811e79)
![Forecast chart](https://github.com/user-attachments/assets/15e293bf-ef5a-42f3-9722-b5902719a5c3)

**Crop quality check** (`image_detection/`)
- Compares an uploaded photo with a set of reference photos using OpenCV's ORB feature matching.
- Returns good, average or bad, with a similarity score and a short explanation.

![Crop quality check](https://github.com/user-attachments/assets/09bfb6fe-7249-41aa-8d55-74679ffde606)

**AgriBot** (`agri_bot/`)
- Gemini chatbot for farming questions in Hindi, Marathi and English.

![AgriBot](https://github.com/user-attachments/assets/b8d94e46-754c-461d-8ea7-f6de36cd7b00)
![AgriBot conversation](https://github.com/user-attachments/assets/3e8422dd-c3c1-4d9b-8a8e-52ff5591d210)

## Built with

| Part | Tools |
| --- | --- |
| Website | React, TypeScript, Vite, Tailwind CSS, shadcn/ui |
| Forecast app | Streamlit, Prophet, pandas, Plotly, Gemini API |
| Quality check | Streamlit, OpenCV, Pillow |
| Chatbot | Streamlit, Gemini API |

## Project structure

```text
agri_predictor/              Price forecast app and price data
agri_bot/                    Multilingual chatbot
image_detection/             Quality check app, reference photos, CNN training script
farm-future-forecast-main/   React website that links to the three apps
```

## Run it locally

You need Python, Node.js and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/roshanraundal15/BazaarBataye.git
cd BazaarBataye
```

Create the two key files. Never commit them.

```text
agri_predictor/.env   GEMINI_API_KEY=your_key
agri_bot/.env         GOOGLE_API_KEY=your_key
```

Then run any of the apps from its own folder:

```bash
cd agri_predictor        # or agri_bot, or image_detection
pip install -r requirements.txt
streamlit run app.py
```

`agri_predictor/app.py` reads its CSV from the Streamlit Cloud path `/mount/src/bazaarbataye/agri_predictor/`. To run it locally, change that line to `maharashtra_market_daily_complete.csv`.

Website:

```bash
cd farm-future-forecast-main
npm install
npm run dev              # http://localhost:8080
```

## Notes

- `image_detection/train_model.py` trains a small CNN on the same photos. The app uses ORB matching, not the CNN.
- The code asks for the `gemini-2.0-flash` model, which Google [shut down in June 2026](https://ai.google.dev/gemini-api/docs/deprecations). Change the name to a current model, such as `gemini-3.6-flash`, to use the chatbot and the written explanations.
- Forecasts come from historical prices only, so treat them as a guide.

## Team

Roshan Raundal, [Karan Panchal](https://github.com/karanpanchallll) and [Mayur Sapkal](https://github.com/mayursapkal41)
