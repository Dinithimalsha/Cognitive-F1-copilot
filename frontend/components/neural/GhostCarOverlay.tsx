import React from 'react';
import { motion } from 'framer-motion';

interface OptimalPoint {
    s: number;
    x: number; // Local Forward
    y: number; // Local Lateral
    velocity: number;
    braking_zone: boolean;
}

interface GhostCarOverlayProps {
    optimalLine?: OptimalPoint[];
    rivalGap?: number; // Seconds. Positive = We are ahead. Negative = We are behind.
}

const GhostCarOverlay: React.FC<GhostCarOverlayProps> = ({ optimalLine = [], rivalGap }) => {
    // ... (existing constants)
    const scale = 1.65;
    const carX = 200;
    const carY = 380;

    // ... (existing points generation)
    const points = optimalLine?.map(pt => {
        const latScale = 10.0;
        const longScale = 1.65;
        const sx = 200 - (pt.y * latScale);
        const sy = 380 - (pt.x * longScale);
        return { sx, sy, braking: pt.braking_zone };
    }) || [];

    const visiblePoints = points.filter(p => p.sy <= 380 && p.sy >= 0);

    // Calculate Rival Position
    // Assume avg speed ~60m/s for visualization if not provided
    // Distance = Gap * Speed
    // If Gap is -1.0s (Rival is 1s ahead), Distance = 60m.
    // Rival Y = 380 - (60 * 1.65) = 380 - 99 = 281.
    // If Gap is +0.5s (Rival is 0.5s behind), Distance = -30m.
    // Rival Y = 380 - (-30 * 1.65) = 380 + 49.5 = 429.5 (Off screen).

    let rivalY = -1000;
    let rivalX = 200; // Assume center for now, or follow line?

    if (rivalGap !== undefined) {
        const vizSpeed = 60.0; // m/s
        const distance = -rivalGap * vizSpeed; // Negate gap: Gap>0 (ahead) -> Dist<0 (behind)
        rivalY = 380 - (distance * scale);

        // Follow the optimal line for X position if possible
        // Find point closest to rivalY
        if (visiblePoints.length > 0) {
            const closest = visiblePoints.reduce((prev, curr) =>
                Math.abs(curr.sy - rivalY) < Math.abs(prev.sy - rivalY) ? curr : prev
            );
            if (Math.abs(closest.sy - rivalY) < 50) {
                rivalX = closest.sx;
            }
        }
    }

    if (!optimalLine && (!rivalGap || rivalY < 0 || rivalY > 400)) return null;

    return (
        <div className="absolute inset-0 pointer-events-none z-0 flex items-center justify-center">
            <svg className="w-full h-full" viewBox="0 0 400 400" preserveAspectRatio="none">
                <defs>
                    <filter id="ghost-glow">
                        <feGaussianBlur stdDeviation="2" result="coloredBlur" />
                        <feMerge>
                            <feMergeNode in="coloredBlur" />
                            <feMergeNode in="SourceGraphic" />
                        </feMerge>
                    </filter>
                </defs>

                {/* Optimal Line */}
                {visiblePoints.map((pt, i) => {
                    if (i === 0) return null;
                    const prev = visiblePoints[i - 1];
                    const color = pt.braking ? '#ff0055' : '#00ffff';
                    return (
                        <line
                            key={i}
                            x1={prev.sx}
                            y1={prev.sy}
                            x2={pt.sx}
                            y2={pt.sy}
                            stroke={color}
                            strokeWidth="3"
                            strokeLinecap="round"
                            opacity="0.6"
                            filter="url(#ghost-glow)"
                        />
                    );
                })}

                {/* Optimal Ghost Marker */}
                {(() => {
                    if (visiblePoints.length < 2) return null;
                    const ghost = visiblePoints.reduce((prev, curr) =>
                        Math.abs(curr.sy - 380) < Math.abs(prev.sy - 380) ? curr : prev
                    );
                    if (Math.abs(ghost.sy - 380) < 20) {
                        return (
                            <g transform={`translate(${ghost.sx}, 380)`}>
                                <circle r="6" fill="none" stroke="#00ffff" strokeWidth="2" opacity="0.8" />
                                <circle r="2" fill="#00ffff" opacity="0.8" />
                                <text y="-10" fill="#00ffff" fontSize="10" textAnchor="middle" opacity="0.8">OPTIMAL</text>
                            </g>
                        );
                    }
                    return null;
                })()}

                {/* Rival Ghost Marker */}
                {rivalGap !== undefined && rivalY >= 0 && rivalY <= 400 && (
                    <g transform={`translate(${rivalX}, ${rivalY})`}>
                        <circle r="8" fill="none" stroke="#ff0055" strokeWidth="2" opacity="0.9" filter="url(#ghost-glow)" />
                        <circle r="4" fill="#ff0055" opacity="0.9" />
                        <text y="-12" fill="#ff0055" fontSize="12" fontWeight="bold" textAnchor="middle" opacity="0.9">
                            RIVAL {rivalGap > 0 ? `+${rivalGap.toFixed(1)}` : rivalGap.toFixed(1)}
                        </text>
                    </g>
                )}

            </svg>
        </div>
    );
};

export default GhostCarOverlay;
