import React from 'react';
import { motion } from 'framer-motion';

interface OvertakeGaugeProps {
    probability: number; // 0 to 1
    zone?: string; // 'straight' | 'corner'
}

const OvertakeGauge: React.FC<OvertakeGaugeProps> = ({ probability, zone = 'straight' }) => {
    // Color mapping
    // < 30%: Red (Wait)
    // 30-70%: Amber (Prepare)
    // > 70%: Green (Push)

    let color = '#ff0055'; // Red
    let label = 'WAIT';

    if (probability > 0.7) {
        color = '#00ff9d'; // Green
        label = 'OVERTAKE';
    } else if (probability > 0.3) {
        color = '#ffbf00'; // Amber
        label = 'PREPARE';
    }

    const percentage = Math.round(probability * 100);
    const circumference = 2 * Math.PI * 40;
    const offset = circumference - (probability * circumference);

    return (
        <div className="relative w-32 h-32 flex items-center justify-center">
            {/* Background Circle */}
            <svg className="w-full h-full transform -rotate-90">
                <circle
                    cx="64"
                    cy="64"
                    r="40"
                    fill="none"
                    stroke="#1a1a1a"
                    strokeWidth="8"
                />
                {/* Progress Circle */}
                <motion.circle
                    cx="64"
                    cy="64"
                    r="40"
                    fill="none"
                    stroke={color}
                    strokeWidth="8"
                    strokeDasharray={circumference}
                    initial={{ strokeDashoffset: circumference }}
                    animate={{ strokeDashoffset: offset }}
                    transition={{ duration: 0.5 }}
                    strokeLinecap="round"
                    style={{ filter: `drop-shadow(0 0 5px ${color})` }}
                />
            </svg>

            {/* Center Text */}
            <div className="absolute flex flex-col items-center">
                <span className="text-2xl font-rajdhani font-bold" style={{ color }}>
                    {percentage}%
                </span>
                <span className="text-[10px] text-titanium-grey tracking-widest font-bold">
                    {label}
                </span>
                {zone && (
                    <span className="text-[8px] text-titanium-grey/70 mt-1 uppercase">
                        {zone} ZONE
                    </span>
                )}
            </div>
        </div>
    );
};

export default OvertakeGauge;
