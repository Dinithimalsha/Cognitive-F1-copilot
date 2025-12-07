"use client";

import React, { useMemo } from 'react';
import { motion } from 'framer-motion';

/**
 * RideHeightSparklines - 4-corner ride height visualization
 * 
 * Shows the ride height of each corner with mini sparklines.
 * Flashes white when car "bottoms out" indicating plank wear risk.
 */

interface RideHeightSparklinesProps {
    heights: {
        fl: number[]; // Array of recent samples
        fr: number[];
        rl: number[];
        rr: number[];
    };
    bottomingThreshold?: number; // mm below which = bottoming
    minHeight?: number;
    maxHeight?: number;
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
    titaniumWhite: '#ffffff',
};

/**
 * Individual sparkline for one corner
 */
const Sparkline: React.FC<{
    data: number[];
    label: string;
    bottomingThreshold: number;
    minHeight: number;
    maxHeight: number;
}> = ({ data, label, bottomingThreshold, minHeight, maxHeight }) => {
    const currentValue = data[data.length - 1] || 0;
    const isBottoming = currentValue <= bottomingThreshold;
    const isLow = currentValue <= bottomingThreshold + 5;

    // Normalize data for SVG path
    const points = useMemo(() => {
        const width = 60;
        const height = 20;
        return data.map((val, i) => {
            const x = (i / (data.length - 1)) * width;
            const normalized = Math.max(0, Math.min(1, (val - minHeight) / (maxHeight - minHeight)));
            const y = height - (normalized * height);
            return `${x},${y}`;
        }).join(' ');
    }, [data, minHeight, maxHeight]);

    // Determine line color
    const lineColor = isBottoming ? COLORS.titaniumWhite :
        isLow ? COLORS.tungstenOrange :
            COLORS.thermalGreen;

    return (
        <motion.div
            className="flex flex-col items-center p-1 rounded"
            style={{
                background: isBottoming ? 'rgba(255,255,255,0.15)' : 'rgba(0,0,0,0.3)',
                border: isBottoming ? '1px solid rgba(255,255,255,0.3)' : '1px solid transparent',
            }}
            animate={isBottoming ? {
                backgroundColor: ['rgba(255,255,255,0.15)', 'rgba(255,255,255,0.3)', 'rgba(255,255,255,0.15)'],
            } : {}}
            transition={{ duration: 0.2, repeat: isBottoming ? Infinity : 0 }}
        >
            {/* Corner Label */}
            <span className="text-[8px] font-medium text-titanium-grey">{label}</span>

            {/* Sparkline SVG */}
            <svg width="60" height="20" className="overflow-visible">
                {/* Bottoming threshold line */}
                <line
                    x1="0" y1={20 - ((bottomingThreshold - minHeight) / (maxHeight - minHeight)) * 20}
                    x2="60" y2={20 - ((bottomingThreshold - minHeight) / (maxHeight - minHeight)) * 20}
                    stroke={COLORS.crimsonLaser}
                    strokeWidth="0.5"
                    strokeDasharray="2,2"
                    opacity="0.5"
                />

                {/* Data line */}
                <motion.polyline
                    points={points}
                    fill="none"
                    stroke={lineColor}
                    strokeWidth="1.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    style={{ filter: `drop-shadow(0 0 2px ${lineColor})` }}
                />

                {/* Current value dot */}
                <motion.circle
                    cx="60"
                    cy={20 - ((currentValue - minHeight) / (maxHeight - minHeight)) * 20}
                    r="2"
                    fill={lineColor}
                    animate={isBottoming ? { r: [2, 3, 2] } : {}}
                    transition={{ duration: 0.2, repeat: isBottoming ? Infinity : 0 }}
                />
            </svg>

            {/* Current Value */}
            <motion.span
                className="text-[9px] font-bold font-rajdhani tabular-nums"
                style={{ color: lineColor }}
                animate={isBottoming ? { opacity: [0.7, 1, 0.7] } : {}}
                transition={{ duration: 0.2, repeat: isBottoming ? Infinity : 0 }}
            >
                {currentValue.toFixed(0)}mm
            </motion.span>
        </motion.div>
    );
};

const RideHeightSparklines: React.FC<RideHeightSparklinesProps> = ({
    heights,
    bottomingThreshold = 5, // 5mm is typical minimum
    minHeight = 0,
    maxHeight = 40,
}) => {
    // Check if any corner is bottoming
    const anyBottoming = [heights.fl, heights.fr, heights.rl, heights.rr].some(
        h => (h[h.length - 1] || 0) <= bottomingThreshold
    );

    return (
        <div
            className="p-2 rounded-lg"
            style={{
                background: 'rgba(10,10,15,0.8)',
                border: anyBottoming ? `1px solid ${COLORS.titaniumWhite}40` : '1px solid rgba(255,255,255,0.05)',
            }}
        >
            <div className="flex justify-between items-center mb-2">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">RIDE HEIGHT</span>
                {anyBottoming && (
                    <motion.span
                        className="text-[8px] font-bold px-1.5 py-0.5 rounded"
                        style={{
                            backgroundColor: 'rgba(255,255,255,0.2)',
                            color: COLORS.titaniumWhite,
                        }}
                        animate={{ opacity: [0.7, 1, 0.7] }}
                        transition={{ duration: 0.2, repeat: Infinity }}
                    >
                        ⚠ BOTTOMING
                    </motion.span>
                )}
            </div>

            {/* 2x2 Grid of Sparklines */}
            <div className="grid grid-cols-2 gap-1">
                <Sparkline
                    data={heights.fl}
                    label="FL"
                    bottomingThreshold={bottomingThreshold}
                    minHeight={minHeight}
                    maxHeight={maxHeight}
                />
                <Sparkline
                    data={heights.fr}
                    label="FR"
                    bottomingThreshold={bottomingThreshold}
                    minHeight={minHeight}
                    maxHeight={maxHeight}
                />
                <Sparkline
                    data={heights.rl}
                    label="RL"
                    bottomingThreshold={bottomingThreshold}
                    minHeight={minHeight}
                    maxHeight={maxHeight}
                />
                <Sparkline
                    data={heights.rr}
                    label="RR"
                    bottomingThreshold={bottomingThreshold}
                    minHeight={minHeight}
                    maxHeight={maxHeight}
                />
            </div>
        </div>
    );
};

export default RideHeightSparklines;
