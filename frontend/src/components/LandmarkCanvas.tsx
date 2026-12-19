import { useEffect, useRef } from "react";
import type { LandmarkFrame, Point3, Point4 } from "../lib/types";

const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const POSE_CONNECTIONS: [number, number][] = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
];

interface LandmarkCanvasProps {
  frame: LandmarkFrame | null;
  mirrored?: boolean;
  showHands?: boolean;
  showPose?: boolean;
  showFace?: boolean;
  restZoneY?: number | null;
  width?: number;
  height?: number;
  className?: string;
}

export function LandmarkCanvas({
  frame,
  mirrored = true,
  showHands = true,
  showPose = true,
  showFace = false,
  restZoneY = null,
  width = 640,
  height = 480,
  className = "",
}: LandmarkCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const mapX = (x: number) => (mirrored ? 1 - x : x) * canvas.width;
    const mapY = (y: number) => y * canvas.height;

    // Optional calibrated rest-zone line
    if (typeof restZoneY === "number" && restZoneY > 0 && restZoneY < 1) {
      const yPx = mapY(restZoneY);
      ctx.save();
      ctx.strokeStyle = "rgba(99, 230, 190, 0.45)";
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(0, yPx);
      ctx.lineTo(canvas.width, yPx);
      ctx.stroke();
      ctx.fillStyle = "rgba(99, 230, 190, 0.85)";
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillText("CALIBRATED REST ZONE", 12, Math.max(14, yPx - 6));
      ctx.restore();
    }

    if (!frame) return;

    // Pose overlay
    if (showPose && frame.pose && frame.pose.length >= 25) {
      const pose: Point4[] = frame.pose;
      ctx.save();
      ctx.strokeStyle = "rgba(138, 151, 168, 0.45)";
      ctx.lineWidth = 2;
      for (const [a, b] of POSE_CONNECTIONS) {
        const pa = pose[a];
        const pb = pose[b];
        if (!pa || !pb) continue;
        if ((pa[3] ?? 1) < 0.25 || (pb[3] ?? 1) < 0.25) continue;
        ctx.beginPath();
        ctx.moveTo(mapX(pa[0]), mapY(pa[1]));
        ctx.lineTo(mapX(pb[0]), mapY(pb[1]));
        ctx.stroke();
      }
      ctx.fillStyle = "rgba(244, 247, 251, 0.5)";
      for (const idx of [11, 12, 13, 14, 15, 16, 23, 24]) {
        const p = pose[idx];
        if (!p || (p[3] ?? 1) < 0.25) continue;
        ctx.beginPath();
        ctx.arc(mapX(p[0]), mapY(p[1]), 3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Face subset overlay
    if (showFace && frame.face && frame.face.length > 0) {
      ctx.save();
      ctx.fillStyle = "rgba(246, 199, 106, 0.7)";
      for (const pt of frame.face) {
        ctx.beginPath();
        ctx.arc(mapX(pt[0]), mapY(pt[1]), 2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Hand overlays (Left = Mint #63E6BE, Right = Primary Blue #438CFF)
    if (showHands) {
      const drawHand = (pts: Point3[] | null, color: string, label: string) => {
        if (!pts || pts.length < 21) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.lineJoin = "round";
        for (const [a, b] of HAND_CONNECTIONS) {
          const pa = pts[a];
          const pb = pts[b];
          ctx.beginPath();
          ctx.moveTo(mapX(pa[0]), mapY(pa[1]));
          ctx.lineTo(mapX(pb[0]), mapY(pb[1]));
          ctx.stroke();
        }
        for (let i = 0; i < pts.length; i++) {
          const pt = pts[i];
          ctx.beginPath();
          ctx.fillStyle = i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20 ? "#F4F7FB" : color;
          ctx.arc(mapX(pt[0]), mapY(pt[1]), i === 0 ? 4.5 : 3, 0, Math.PI * 2);
          ctx.fill();
        }
        // Subtle wrist label
        const wrist = pts[0];
        ctx.fillStyle = color;
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.fillText(label, mapX(wrist[0]) + 8, mapY(wrist[1]) + 4);
        ctx.restore();
      };

      drawHand(frame.left_hand, "#63E6BE", "L");
      drawHand(frame.right_hand, "#438CFF", "R");
    }
  }, [frame, mirrored, showHands, showPose, showFace, restZoneY]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      aria-hidden="true"
      className={`pointer-events-none ${className}`}
    />
  );
}
