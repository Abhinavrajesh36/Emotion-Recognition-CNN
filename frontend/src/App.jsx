import React, { useEffect, useRef, useState } from "react";
import Webcam from "react-webcam";

const WS_URL = "ws://localhost:8000/ws/emotion";

function App() {
  const webcamRef = useRef(null);
  const canvasRef = useRef(null);
  const wsRef = useRef(null);
  const [results, setResults] = useState([]);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onerror = () => setConnected(false);
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setResults(data.results || []);
    };

    return () => ws.close();
  }, []);

  useEffect(() => {
    const interval = setInterval(() => {
      if (!webcamRef.current || !wsRef.current || wsRef.current.readyState !== 1) return;
      const screenshot = webcamRef.current.getScreenshot();
      if (!screenshot) return;
      wsRef.current.send(JSON.stringify({ image_base64: screenshot }));
    }, 250);

    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    const video = webcamRef.current?.video;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;

    const ctx = canvas.getContext("2d");
    const draw = () => {
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      results.forEach((r) => {
        const [x1, y1, x2, y2] = r.box;
        ctx.strokeStyle = "#00ff88";
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        ctx.fillStyle = "rgba(0,0,0,0.6)";
        ctx.fillRect(x1, y1 - 28, 180, 24);
        ctx.fillStyle = "#ffffff";
        ctx.font = "16px Arial";
        ctx.fillText(
          `#${r.id} ${r.emotion} ${(r.confidence * 100).toFixed(1)}%`,
          x1 + 6,
          y1 - 10
        );
      });

      requestAnimationFrame(draw);
    };

    draw();
  }, [results]);

  return (
    <div style={{ padding: 20, fontFamily: "Arial, sans-serif", background: "#111", color: "#fff", minHeight: "100vh" }}>
      <h1>Multi-Person Emotion Recognition</h1>
      <p>Status: {connected ? "Connected" : "Disconnected"}</p>

      <div style={{ position: "relative", width: 640 }}>
        <Webcam
          ref={webcamRef}
          audio={false}
          screenshotFormat="image/jpeg"
          width={640}
          height={480}
          videoConstraints={{ width: 640, height: 480, facingMode: "user" }}
          style={{ position: "absolute", top: 0, left: 0, zIndex: 1 }}
        />
        <canvas
          ref={canvasRef}
          width={640}
          height={480}
          style={{ position: "absolute", top: 0, left: 0, zIndex: 2 }}
        />
      </div>

      <div style={{ marginTop: 500 }}>
        <h2>Detected People</h2>
        {results.length === 0 ? (
          <p>No faces detected.</p>
        ) : (
          results.map((r) => (
            <div key={r.id} style={{ marginBottom: 8 }}>
              Person #{r.id} — <b>{r.emotion}</b> ({(r.confidence * 100).toFixed(1)}%)
            </div>
          ))
        )}
      </div>
    </div>
  );
}

export default App;
