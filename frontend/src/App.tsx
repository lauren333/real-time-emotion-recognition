import { useCallback, useState } from "react";
import type { FacePrediction } from "./api/predict";
import CameraPanel from "./components/CameraPanel";
import Header from "./components/Header";
import PredictionPanel from "./components/PredictionPanel";
import "./index.css";

export default function App() {
  // Detected faces and their predictions 
  const [faces, setFaces] = useState<FacePrediction[]>([]);
  // Time camera is open
  const [processingMs, setProcessingMs] = useState<number | null>(null);
  // Whether camera is active or not
  const [active, setActive] = useState(false);
  // Language selection for UI
  const [language, setLanguage] = useState<"en" | "es">("en");

  // Pass the predictions from the CameraPanel to the PredictionPanel
  const handlePredictions = useCallback(
    (nextFaces: FacePrediction[], ms: number) => {
      setFaces(nextFaces);
      setProcessingMs(ms);
      setActive(true);
    },
    [],
  );

  const es = language === "es";

  return (
    <div className="app-shell">
      {/* Language Button */}
      <Header language={language} onLanguageChange={setLanguage} />

      <main className="main-content">
        <section className="hero-section">
          {/* Header, Subheader */}
          <h1>
            {es ? "Reconocimiento de" : "Real-Time Facial"}
            <br />
            <span>
              {es
                ? "expresiones faciales."
                : "Expression Recognition."}
            </span>
          </h1>
          <p>
            {es
              ? "Combina YOLO11n ajustado para detectar y rastrear rostros con una CNN diseñada e implementada en PyTorch, entrenada para clasificar siete categorías de expresiones faciales. Las predicciones se estabilizan mediante votación mayoritaria en tiempo real."
              : "Combines a fine-tuned YOLO11n model for face detection and tracking with a custom-designed PyTorch CNN trained to classify seven facial expression categories, using majority voting to stabilize real-time predictions."} 
          </p>
        </section>
        <section className="workspace">
          {/* Camera Panel Component: Pass the prediction callback and selected language as props */}
          <CameraPanel
            onPredictions={handlePredictions}
            language={language}
          />
          {/* Prediction Panel Component: Pass detected faces, processing time, camera status, and language as props */}
          <PredictionPanel
            faces={faces}
            processingMs={processingMs}
            active={active}
            language={language}
          />
        </section>
        {/* Footer Section */}
        <footer className="app-footer">
          <span>REACT · PYTORCH · FASTAPI</span>
          <span>AI-POWERED COMPUTER VISION</span>
        </footer>
      </main>
    </div>
  );
}