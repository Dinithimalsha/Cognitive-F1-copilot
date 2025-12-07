"use client";

import React from 'react';
import { motion } from 'framer-motion';

/**
 * MGUKClipping - MGU-K energy deployment limit monitor
 * 
 * Shows when electrical deployment is cut short due to 4MJ/lap limit.
 * This tells the engineer the driver is wasting potential energy.
 */

interface MGUKClippingProps {
    currentDeploy: number;  // Current deployment energy (0-4 MJ)
    lapLimit: number;       // Limit per lap (typically 4 MJ)
    isClipping: boolean;    // True if currently clipping
    deploymentPhase: 'deploy' | 'harvest' | 'idle';
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
};

const MGUKClipping: React.FC<MGUKClippingProps> = ({
    currentDeploy,
    lapLimit,
    isClipping,
    deploymentPhase,
}) => {
    const percentage = (currentDeploy / lapLimit) * 100;
    const remaining = Math.max(0, lapLimit - currentDeploy);

    // Determine status color
    const statusColor = isClipping ? COLORS.crimsonLaser :
        percentage > 90 ? COLORS.tungstenOrange :
            COLORS.thermalGreen;

    return (
        <div className="p-2 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
            <div className="flex justify-between items-center mb-2">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">MGU-K DEPLOY</span>

                {/* Fixed-width status container - never causes layout shift */}
                <div className="flex items-center gap-1.5 min-w-[80px] justify-end">
                    {/* Status Indicator Dot - always visible, changes color */}
                    <motion.div
                        className="w-1.5 h-1.5 rounded-full"
                        style={{ backgroundColor: statusColor }}
                        animate={isClipping ? {
                            scale: [1, 1.4, 1],
                            opacity: [0.7, 1, 0.7],
                        } : {
                            scale: 1,
                            opacity: 1,
                        }}
                        transition={{ duration: 0.4, repeat: isClipping ? Infinity : 0 }}
                    />

                    {/* Phase Badge - fixed width, text changes */}
                    <motion.span
                        className="text-[8px] font-bold px-1.5 py-0.5 rounded min-w-[52px] text-center"
                        style={{
                            backgroundColor: isClipping
                                ? `${COLORS.crimsonLaser}25`
                                : deploymentPhase === 'deploy'
                                    ? `${COLORS.synapseCyan}15`
                                    : deploymentPhase === 'harvest'
                                        ? `${COLORS.thermalGreen}15`
                                        : 'rgba(255,255,255,0.05)',
                            color: isClipping
                                ? COLORS.crimsonLaser
                                : deploymentPhase === 'deploy'
                                    ? COLORS.synapseCyan
                                    : deploymentPhase === 'harvest'
                                        ? COLORS.thermalGreen
                                        : 'rgba(255,255,255,0.4)',
                            border: `1px solid ${isClipping
                                ? `${COLORS.crimsonLaser}40`
                                : 'transparent'}`,
                        }}
                        animate={isClipping ? {
                            borderColor: [`${COLORS.crimsonLaser}20`, `${COLORS.crimsonLaser}60`, `${COLORS.crimsonLaser}20`],
                        } : {}}
                        transition={{ duration: 0.5, repeat: isClipping ? Infinity : 0 }}
                    >
                        {isClipping ? 'CLIP' : deploymentPhase.toUpperCase()}
                    </motion.span>
                </div>
            </div>

            {/* Energy Bar */}
            <div className="relative h-5 bg-black/50 rounded overflow-hidden">
                {/* Segments (4 MJ = 4 segments) */}
                <div className="absolute inset-0 flex">
                    {[0, 1, 2, 3].map((i) => (
                        <div
                            key={i}
                            className="flex-1 border-r border-white/10 last:border-0"
                        />
                    ))}
                </div>

                {/* Fill */}
                <motion.div
                    className="absolute top-0 bottom-0 left-0"
                    style={{
                        background: isClipping
                            ? `linear-gradient(90deg, ${statusColor}80, ${statusColor})`
                            : `linear-gradient(90deg, ${statusColor}60, ${statusColor})`,
                        boxShadow: `0 0 10px ${statusColor}40`,
                    }}
                    animate={{
                        width: `${percentage}%`,
                        opacity: isClipping ? [0.7, 1, 0.7] : 1,
                    }}
                    transition={{
                        width: { duration: 0.3 },
                        opacity: { duration: 0.3, repeat: isClipping ? Infinity : 0 },
                    }}
                />

                {/* Value Overlay */}
                <div className="absolute inset-0 flex items-center justify-center">
                    <span className="text-xs font-bold font-rajdhani tabular-nums" style={{ color: statusColor }}>
                        {currentDeploy.toFixed(2)} / {lapLimit} MJ
                    </span>
                </div>
            </div>

            {/* Remaining indicator */}
            <div className="flex justify-between mt-1">
                <span className="text-[7px] text-titanium-grey/50">
                    {percentage.toFixed(0)}% used
                </span>
                <motion.span
                    className="text-[7px] font-bold"
                    style={{ color: statusColor }}
                    animate={remaining < 0.5 ? { opacity: [0.5, 1, 0.5] } : {}}
                    transition={{ duration: 0.5, repeat: remaining < 0.5 ? Infinity : 0 }}
                >
                    {remaining.toFixed(2)} MJ remaining
                </motion.span>
            </div>
        </div>
    );
};

export default MGUKClipping;
