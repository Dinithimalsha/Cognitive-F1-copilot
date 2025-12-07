"use client";

import React from 'react';
import { motion } from 'framer-motion';

/**
 * GhostComparison - Theoretical best / rival comparison overlay
 * 
 * Shows a faint "ghost" number next to actual lap times for 
 * instant benchmarking without mental math.
 */

interface GhostComparisonProps {
    actual: string | number;
    ghost: string | number;
    ghostLabel?: string;
    format?: 'time' | 'delta' | 'number';
    size?: 'sm' | 'md' | 'lg';
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
    titaniumWhite: '#ffffff',
};

// Format time in mm:ss.sss
const formatTime = (value: string | number): string => {
    if (typeof value === 'string') return value;
    const mins = Math.floor(value / 60);
    const secs = (value % 60).toFixed(3);
    return `${mins}:${secs.padStart(6, '0')}`;
};

// Format delta with sign
const formatDelta = (value: string | number): string => {
    if (typeof value === 'string') return value;
    const sign = value >= 0 ? '+' : '';
    return `${sign}${value.toFixed(3)}`;
};

const GhostComparison: React.FC<GhostComparisonProps> = ({
    actual,
    ghost,
    ghostLabel = 'GHOST',
    format = 'time',
    size = 'md',
}) => {
    // Format values
    const formattedActual = format === 'time' ? formatTime(actual) :
        format === 'delta' ? formatDelta(actual) :
            String(actual);
    const formattedGhost = format === 'time' ? formatTime(ghost) :
        format === 'delta' ? formatDelta(ghost) :
            String(ghost);

    // Calculate if we're ahead or behind
    const numActual = typeof actual === 'number' ? actual : parseFloat(actual);
    const numGhost = typeof ghost === 'number' ? ghost : parseFloat(ghost);
    const isBetter = format === 'delta' ? numActual < numGhost : numActual < numGhost;

    // Size classes
    const sizeClasses = {
        sm: { actual: 'text-sm', ghost: 'text-[10px]' },
        md: { actual: 'text-lg', ghost: 'text-xs' },
        lg: { actual: 'text-2xl', ghost: 'text-sm' },
    };

    return (
        <div className="inline-flex items-baseline gap-2 font-rajdhani tabular-nums">
            {/* Actual Value */}
            <motion.span
                className={`${sizeClasses[size].actual} font-bold`}
                style={{ color: COLORS.titaniumWhite }}
            >
                {formattedActual}
            </motion.span>

            {/* Ghost Value */}
            <motion.div
                className="flex items-baseline gap-1 opacity-40"
                whileHover={{ opacity: 0.7 }}
            >
                <span className="text-[7px] text-titanium-grey">{ghostLabel}</span>
                <span
                    className={`${sizeClasses[size].ghost} font-medium`}
                    style={{ color: isBetter ? COLORS.thermalGreen : COLORS.tungstenOrange }}
                >
                    {formattedGhost}
                </span>
            </motion.div>
        </div>
    );
};

/**
 * LapTimeWithGhost - Complete lap time display with ghost comparison
 */
export const LapTimeWithGhost: React.FC<{
    currentLap: number;
    lastLapTime: number;
    theoreticalBest: number;
    rivalTime?: number;
}> = ({ currentLap, lastLapTime, theoreticalBest, rivalTime }) => {
    const deltaToTheo = lastLapTime - theoreticalBest;
    const deltaToRival = rivalTime ? lastLapTime - rivalTime : null;

    return (
        <div className="p-2 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
            <div className="flex justify-between items-center mb-1">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">LAP {currentLap}</span>
            </div>

            {/* Last Lap Time with Theoretical Ghost */}
            <GhostComparison
                actual={lastLapTime}
                ghost={theoreticalBest}
                ghostLabel="THEO"
                format="time"
                size="lg"
            />

            {/* Delta to Theoretical */}
            <div className="mt-1 flex items-center gap-2">
                <span className="text-[8px] text-titanium-grey">Δ THEO:</span>
                <motion.span
                    className="text-sm font-bold font-rajdhani tabular-nums"
                    style={{
                        color: deltaToTheo <= 0 ? COLORS.thermalGreen :
                            deltaToTheo <= 0.5 ? COLORS.synapseCyan :
                                COLORS.tungstenOrange
                    }}
                >
                    {deltaToTheo >= 0 ? '+' : ''}{deltaToTheo.toFixed(3)}s
                </motion.span>

                {/* Rival Delta if available */}
                {deltaToRival !== null && (
                    <>
                        <span className="text-titanium-grey/30">|</span>
                        <span className="text-[8px] text-titanium-grey">Δ RIVAL:</span>
                        <motion.span
                            className="text-sm font-bold font-rajdhani tabular-nums"
                            style={{
                                color: deltaToRival <= 0 ? COLORS.thermalGreen : COLORS.crimsonLaser
                            }}
                        >
                            {deltaToRival >= 0 ? '+' : ''}{deltaToRival.toFixed(3)}s
                        </motion.span>
                    </>
                )}
            </div>
        </div>
    );
};

export default GhostComparison;
