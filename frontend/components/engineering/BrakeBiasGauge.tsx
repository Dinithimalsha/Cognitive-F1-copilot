"use client";

import React from 'react';
import { motion } from 'framer-motion';

/**
 * BrakeBiasGauge - Dynamic brake bias slider visualization
 * 
 * Shows the brake bias shifting forward/rearward corner-by-corner.
 * F1 cars typically run 53-58% front bias.
 */

interface BrakeBiasGaugeProps {
    biasPercent: number; // Front brake bias (50-65%)
    isAdjusting?: boolean;
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
    titaniumWhite: '#ffffff',
};

// Optimal range for F1 brake bias
const OPTIMAL_MIN = 54;
const OPTIMAL_MAX = 58;

const BrakeBiasGauge: React.FC<BrakeBiasGaugeProps> = ({
    biasPercent,
    isAdjusting = false
}) => {
    // Clamp to realistic range
    const bias = Math.max(50, Math.min(65, biasPercent));

    // Calculate position (0-100% of slider)
    const position = ((bias - 50) / 15) * 100;

    // Determine color based on optimal range
    const isOptimal = bias >= OPTIMAL_MIN && bias <= OPTIMAL_MAX;
    const indicatorColor = isOptimal ? COLORS.thermalGreen :
        bias < OPTIMAL_MIN ? COLORS.synapseCyan : COLORS.tungstenOrange;

    return (
        <div className="p-2 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
            <div className="flex justify-between items-center mb-2">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">BRAKE BIAS</span>
                <motion.span
                    className="text-sm font-bold font-rajdhani tabular-nums"
                    style={{ color: indicatorColor }}
                    animate={isAdjusting ? { scale: [1, 1.1, 1] } : {}}
                    transition={{ duration: 0.3, repeat: isAdjusting ? Infinity : 0 }}
                >
                    {bias.toFixed(1)}% F
                </motion.span>
            </div>

            {/* Slider Track */}
            <div className="relative h-4 bg-black/50 rounded-full overflow-hidden">
                {/* Optimal Zone Indicator */}
                <div
                    className="absolute top-0 bottom-0 opacity-20"
                    style={{
                        left: `${((OPTIMAL_MIN - 50) / 15) * 100}%`,
                        width: `${((OPTIMAL_MAX - OPTIMAL_MIN) / 15) * 100}%`,
                        background: COLORS.thermalGreen,
                    }}
                />

                {/* Track Labels */}
                <div className="absolute inset-0 flex justify-between items-center px-2">
                    <span className="text-[7px] text-titanium-grey/50">REAR</span>
                    <span className="text-[7px] text-titanium-grey/50">FRONT</span>
                </div>

                {/* Bias Indicator */}
                <motion.div
                    className="absolute top-0 bottom-0 w-1 rounded-full"
                    style={{
                        backgroundColor: indicatorColor,
                        boxShadow: `0 0 8px ${indicatorColor}`,
                        left: `${position}%`,
                    }}
                    animate={{
                        left: `${position}%`,
                        boxShadow: isAdjusting
                            ? [`0 0 8px ${indicatorColor}`, `0 0 16px ${indicatorColor}`, `0 0 8px ${indicatorColor}`]
                            : `0 0 8px ${indicatorColor}`
                    }}
                    transition={{ duration: 0.3 }}
                />
            </div>

            {/* Scale */}
            <div className="flex justify-between mt-1 text-[7px] text-titanium-grey/40">
                <span>50%</span>
                <span>55%</span>
                <span>60%</span>
                <span>65%</span>
            </div>
        </div>
    );
};

export default BrakeBiasGauge;
