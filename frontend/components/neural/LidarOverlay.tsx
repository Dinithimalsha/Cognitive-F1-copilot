import React from 'react';
import { motion } from 'framer-motion';

interface LidarRay {
    distance: number;
    curvature: number;
    color: string;
}

interface LidarOverlayProps {
    rays?: LidarRay[];
}

const LidarOverlay: React.FC<LidarOverlayProps> = ({ rays = [] }) => {
    if (!rays || rays.length === 0) return null;

    // Map color names to hex/rgba
    const getColor = (colorName: string) => {
        switch (colorName) {
            case 'green': return '#00ff00';
            case 'amber': return '#ffbf00';
            case 'red': return '#ff0000';
            default: return '#00ff00';
        }
    };

    return (
        <div className="absolute inset-0 pointer-events-none z-10 flex items-center justify-center">
            <svg className="w-full h-full" viewBox="0 0 400 400" preserveAspectRatio="none">
                <defs>
                    <filter id="glow">
                        <feGaussianBlur stdDeviation="2.5" result="coloredBlur" />
                        <feMerge>
                            <feMergeNode in="coloredBlur" />
                            <feMergeNode in="SourceGraphic" />
                        </feMerge>
                    </filter>
                </defs>

                {/* Car Position Marker (Bottom Center) */}
                <circle cx="200" cy="380" r="5" fill="#00ffff" opacity="0.5" />

                {rays.map((ray, index) => {
                    // Map distance (0-200m) to Y-axis (380 -> 50)
                    // 200m = top of screen roughly
                    const normalizedDist = Math.min(ray.distance / 200, 1.0);
                    const y2 = 380 - (normalizedDist * 330);

                    // Map curvature (-1 to 1) to X-axis deflection
                    // 0 = center (200)
                    // +1 = right (350)
                    // -1 = left (50)
                    const x2 = 200 + (ray.curvature * 150 * normalizedDist); // Deflection increases with distance

                    const color = getColor(ray.color);

                    return (
                        <motion.g key={index}>
                            <motion.line
                                x1="200"
                                y1="380"
                                x2={x2}
                                y2={y2}
                                stroke={color}
                                strokeWidth="2"
                                strokeLinecap="round"
                                filter="url(#glow)"
                                initial={{ pathLength: 0, opacity: 0 }}
                                animate={{
                                    pathLength: 1,
                                    opacity: 0.8,
                                    x2: x2,
                                    y2: y2,
                                    stroke: color
                                }}
                                transition={{ duration: 0.2 }}
                            />
                            {/* Distance Marker Text */}
                            <text
                                x={x2}
                                y={y2 - 5}
                                fill={color}
                                fontSize="10"
                                textAnchor="middle"
                                opacity="0.8"
                            >
                                {Math.round(ray.distance)}m
                            </text>
                        </motion.g>
                    );
                })}
            </svg>

            {/* HUD Label */}
            <div className="absolute top-4 left-4 text-xs font-rajdhani text-synapse-cyan tracking-widest opacity-70">
                NEURAL LIDAR ACTIVE
            </div>
        </div>
    );
};

export default LidarOverlay;
