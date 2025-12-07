import React, { useEffect, useState, useRef } from 'react';
import { motion } from 'framer-motion';

interface RewardGraphProps {
    currentReward: number;
    width?: number;
    height?: number;
}

const MAX_POINTS = 50;

const RewardGraph: React.FC<RewardGraphProps> = ({ currentReward, width = 300, height = 100 }) => {
    const [data, setData] = useState<number[]>(new Array(MAX_POINTS).fill(0));

    useEffect(() => {
        setData(prev => {
            const newData = [...prev, currentReward];
            if (newData.length > MAX_POINTS) {
                return newData.slice(newData.length - MAX_POINTS);
            }
            return newData;
        });
    }, [currentReward]);

    // Calculate path
    const getPath = () => {
        if (data.length < 2) return "";

        // Map data to SVG coordinates
        // Y-axis: -10 to +10 range (rewards are usually small)
        // X-axis: 0 to width

        const points = data.map((val, i) => {
            const x = (i / (MAX_POINTS - 1)) * width;
            // Normalize reward: assume range -5 to +5 for visualization
            // Invert Y because SVG 0 is top
            const normalizedY = Math.max(-5, Math.min(5, val));
            const y = (height / 2) - (normalizedY / 5) * (height / 2);
            return `${x},${y}`;
        });

        return `M ${points.join(' L ')}`;
    };

    return (
        <div className="w-full h-full relative bg-black/20 rounded-lg overflow-hidden border border-white/10 p-2">
            <div className="absolute top-2 left-2 text-[10px] text-titanium-grey font-rajdhani tracking-wider">
                INSTANT REWARD SIGNAL
            </div>
            <div className="absolute top-2 right-2 text-xs font-mono text-quantum-mint">
                {currentReward.toFixed(2)}
            </div>

            <svg width="100%" height="100%" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none">
                {/* Zero Line */}
                <line
                    x1="0" y1={height / 2}
                    x2={width} y2={height / 2}
                    stroke="#ffffff"
                    strokeOpacity="0.1"
                    strokeDasharray="4 4"
                />

                {/* Signal Line */}
                <motion.path
                    d={getPath()}
                    fill="none"
                    stroke="#00ff9d" // Quantum Mint
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    initial={false}
                    animate={{ d: getPath() }}
                    transition={{ type: "tween", ease: "linear", duration: 0.1 }}
                />

                {/* Gradient Fill (Optional, maybe too heavy) */}
            </svg>
        </div>
    );
};

export default RewardGraph;
