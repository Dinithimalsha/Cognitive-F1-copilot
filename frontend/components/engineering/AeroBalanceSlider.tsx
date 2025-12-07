"use client";

import React from 'react';
import { motion } from 'framer-motion';

/**
 * AeroBalanceSlider - Center of Pressure visualization
 * 
 * Shows the aerodynamic balance shifting fore/aft as Active Aero adjusts.
 * X-Mode = Max downforce (CoP forward), Z-Mode = Efficiency (CoP neutral)
 */

interface AeroBalanceSliderProps {
    copPercent: number; // Center of Pressure position (40-60%, 50 = neutral)
    aeroMode: 'x-mode' | 'z-mode' | 'balanced';
    drs: boolean;
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
};

const MODE_COLORS = {
    'x-mode': COLORS.crimsonLaser, // Max downforce
    'z-mode': COLORS.thermalGreen, // Efficiency
    'balanced': COLORS.synapseCyan,
};

const AeroBalanceSlider: React.FC<AeroBalanceSliderProps> = ({
    copPercent,
    aeroMode,
    drs
}) => {
    const cop = Math.max(35, Math.min(65, copPercent));
    const position = ((cop - 35) / 30) * 100;
    const modeColor = MODE_COLORS[aeroMode];

    return (
        <div className="p-2 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
            <div className="flex justify-between items-center mb-2">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">AERO BALANCE</span>
                <div className="flex items-center gap-2">
                    {/* Aero Mode Badge */}
                    <motion.span
                        className="text-[8px] font-bold px-1.5 py-0.5 rounded"
                        style={{
                            backgroundColor: `${modeColor}20`,
                            color: modeColor,
                            border: `1px solid ${modeColor}40`,
                        }}
                        animate={{ opacity: [0.7, 1, 0.7] }}
                        transition={{ duration: 1.5, repeat: Infinity }}
                    >
                        {aeroMode.toUpperCase()}
                    </motion.span>
                    {/* DRS Indicator */}
                    {drs && (
                        <motion.span
                            className="text-[8px] font-bold px-1.5 py-0.5 rounded"
                            style={{
                                backgroundColor: `${COLORS.thermalGreen}20`,
                                color: COLORS.thermalGreen,
                                border: `1px solid ${COLORS.thermalGreen}40`,
                            }}
                            animate={{ scale: [1, 1.05, 1] }}
                            transition={{ duration: 0.5, repeat: Infinity }}
                        >
                            DRS
                        </motion.span>
                    )}
                </div>
            </div>

            {/* Car Silhouette Track */}
            <div className="relative h-8 bg-black/50 rounded-lg overflow-hidden">
                {/* Car outline (simplified top view) */}
                <svg className="absolute inset-0 w-full h-full opacity-20" viewBox="0 0 100 32">
                    {/* Nose */}
                    <path d="M50,2 L55,8 L45,8 Z" fill="currentColor" className="text-white" />
                    {/* Body */}
                    <rect x="38" y="8" width="24" height="16" rx="2" fill="currentColor" className="text-white" />
                    {/* Rear wing */}
                    <rect x="35" y="24" width="30" height="4" rx="1" fill="currentColor" className="text-white" />
                    {/* Wheels */}
                    <ellipse cx="35" cy="10" rx="4" ry="3" fill="currentColor" className="text-white" />
                    <ellipse cx="65" cy="10" rx="4" ry="3" fill="currentColor" className="text-white" />
                    <ellipse cx="35" cy="22" rx="4" ry="3" fill="currentColor" className="text-white" />
                    <ellipse cx="65" cy="22" rx="4" ry="3" fill="currentColor" className="text-white" />
                </svg>

                {/* CoP Indicator Line */}
                <motion.div
                    className="absolute top-0 bottom-0 w-0.5"
                    style={{
                        left: `${position}%`,
                        background: `linear-gradient(180deg, ${modeColor}00 0%, ${modeColor} 50%, ${modeColor}00 100%)`,
                    }}
                    animate={{
                        left: `${position}%`,
                        opacity: [0.7, 1, 0.7],
                    }}
                    transition={{ duration: 0.3 }}
                />

                {/* CoP Dot */}
                <motion.div
                    className="absolute top-1/2 -translate-y-1/2 w-3 h-3 rounded-full"
                    style={{
                        left: `${position}%`,
                        marginLeft: '-6px',
                        backgroundColor: modeColor,
                        boxShadow: `0 0 10px ${modeColor}`,
                    }}
                    animate={{
                        left: `${position}%`,
                        scale: [1, 1.2, 1],
                    }}
                    transition={{
                        left: { duration: 0.5 },
                        scale: { duration: 1, repeat: Infinity },
                    }}
                />

                {/* Neutral Center Line */}
                <div
                    className="absolute top-0 bottom-0 w-px bg-white/20"
                    style={{ left: '50%' }}
                />
            </div>

            {/* Labels */}
            <div className="flex justify-between mt-1 text-[7px] text-titanium-grey/50">
                <span>↑ UNDERSTEER</span>
                <span className="text-titanium-grey">CoP: {cop.toFixed(1)}%</span>
                <span>OVERSTEER ↓</span>
            </div>
        </div>
    );
};

export default AeroBalanceSlider;
