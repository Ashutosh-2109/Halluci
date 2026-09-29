# Halluci: Keeping the Backend Running

To use the Chrome Extension, the FastAPI backend needs to be running. If you don't want to open a terminal and run `python main.py` every single time, here are the two best solutions:

## Option 1: Run Locally on Windows Startup (Free & Fast)
I've created a file called `start_halluci.bat` in the root of the project.

To make the backend start automatically in the background every time you turn on your PC:
1. Press `Win + R`, type `shell:startup`, and press **Enter**. This opens your Windows Startup folder.
2. Right-click inside the folder, select **New -> Shortcut**.
3. Point the shortcut to the `start_halluci.bat` file in your project folder.
4. (Optional) Right-click the newly created shortcut -> **Properties**, and set **Run:** to `Minimized` so it doesn't pop up a black window on your screen when you boot up.

## Option 2: Deploy to the Cloud (Always-On)
If you want to use the extension on multiple devices or share it with friends, you can deploy the backend to a free cloud host like **Render** or **Railway.app**.

**Steps for Render.com (Free Tier):**
1. Push this whole folder to a private GitHub repository.
2. Create an account on [Render](https://render.com).
3. Create a **New Web Service**, connect your GitHub repo.
4. Set the **Build Command** to: `pip install -r backend/requirements.txt`
5. Set the **Start Command** to: `cd backend && uvicorn main:app --host 0.0.0.0 --port 10000`
6. Once deployed, Render will give you a public URL (e.g., `https://halluci-api.onrender.com`).
7. Update `extension/popup.js` to point to that new URL instead of `http://localhost:8000/analyze`.

> **Note:** The cloud option might require a bit more memory because the DeBERTa model is ~500MB, so a free tier might occasionally struggle to load it. Running it locally (Option 1) is entirely free and uses your own computer's RAM.
