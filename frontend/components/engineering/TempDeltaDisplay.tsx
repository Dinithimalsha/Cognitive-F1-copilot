"use client";

import React from 'react';
import { motion } from 'framer-motion';

/**
 * TempDeltaDisplay - Temperature delta to limit visualization
 * 
 * Instead of showing absolute temps (e.g., "Engine: 110°C"),
 * shows delta to limit (e.g., "-5°C" meaning 5 degrees safe).
 */

interface TempDeltaDisplayProps {
    temps: {
        engine: { current: number; limit: number };
        ers: { current: number; limit: number };
        brakeFL: { current: number; limit: number };
        brakeFR: { current: number; limit: number };
        brakeRL: { current: number; limit: number };
        brakeRR: { current: number; limit: number };
    };
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
};

/**
 * Single temp delta indicator
 */
const TempDelta: React.FC<{
    label: string;
    current: number;
    limit: number;
    compact?: boolean;
}> = ({ label, current, limit, compact = false }) => {
    const delta = limit - current;
    const percentage = (current / limit) * 100;

    // Color based on delta
    const color = delta <= 0 ? COLORS.crimsonLaser :
        delta <= 5 ? COLORS.tungstenOrange :
            delta <= 15 ? COLORS.synapseCyan :
                COLORS.thermalGreen;

    const isOverheating = delta <= 0;
    const isWarning = delta > 0 && delta <= 5;

    return (
        <motion.div
            className={`flex ${compact ? 'flex-row items-center gap-1' : 'flex-col'} p-1 rounded`}
            style={{
                background: isOverheating ? 'rgba(255,0,85,0.15)' : 'rgba(0,0,0,0.3)',
                border: isOverheating ? `1px solid ${COLORS.crimsonLaser}40` : '1px solid transparent',
            }}
            animate={isOverheating ? {
                boxShadow: [`0 0 0px ${COLORS.crimsonLaser}`, `0 0 8px ${COLORS.crimsonLaser}`, `0 0 0px ${COLORS.crimsonLaser}`],
            } : {}}
            transition={{ duration: 0.3, repeat: isOverheating ? Infinity : 0 }}
        >
            {/* Label */}
            <span className="text-[7px] font-medium text-titanium-grey">{label}</span>

            {/* Delta Value */}
            <motion.span
                className={`${compact ? 'text-[10px]' : 'text-sm'} font-bold font-rajdhani tabular-nums`}
                style={{ color }}
                animate={isWarning || isOverheating ? { opacity: [0.7, 1, 0.7] } : {}}
                transition={{ duration: isOverheating ? 0.3 : 0.5, repeat: (isWarning || isOverheating) ? Infinity : 0 }}
            >
                {delta > 0 ? `-${delta.toFixed(0)}°C` : `+${Math.abs(delta).toFixed(0)}°C`}
            </motion.span>

            {/* Mini Progress Bar (only for non-compact) */}
            {!compact && (
                <div className="w-full h-1 bg-black/50 rounded-full overflow-hidden mt-0.5">
                    <motion.div
                        className="h-full rounded-full"
                        style={{
                            backgroundColor: color,
                            width: `${Math.min(100, percentage)}%`,
                        }}
                        animate={{ width: `${Math.min(100, percentage)}%` }}
                        transition={{ duration: 0.3 }}
                    />
                </div>
            )}
        </motion.div>
    );
};

const TempDeltaDisplay: React.FC<TempDeltaDisplayProps> = ({ temps }) => {
    // Check for any critical temps
    const anyCritical = Object.values(temps).some(t => (t.limit - t.current) <= 0);
    const anyWarning = Object.values(temps).some(t => {
        const delta = t.limit - t.current;
        return delta > 0 && delta <= 5;
    });

    return (
        <div
            className="p-2 rounded-lg"
            style={{
                background: 'rgba(10,10,15,0.8)',
                border: anyCritical ? `1px solid ${COLORS.crimsonLaser}40` : '1px solid rgba(255,255,255,0.05)',
            }}
        >
            <div className="flex justify-between items-center mb-2">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">TEMP Δ LIMITS</span>
                {anyCritical && (
                    <motion.span
                        className="text-[8px] font-bold px-1.5 py-0.5 rounded"
                        style={{ backgroundColor: `${COLORS.crimsonLaser}30`, color: COLORS.crimsonLaser }}
                        animate={{ opacity: [0.7, 1, 0.7] }}
                        transition={{ duration: 0.3, repeat: Infinity }}
                    >
                        ⚠ OVERHEAT
                    </motion.span>
                )}
                {!anyCritical && anyWarning && (
                    <motion.span
                        className="text-[8px] font-bold px-1.5 py-0.5 rounded"
                        style={{ backgroundColor: `${COLORS.tungstenOrange}30`, color: COLORS.tungstenOrange }}
                    >
                        MARGINAL
                    </motion.span>
                )}
            </div>

            {/* Main Components */}
            <div className="grid grid-cols-2 gap-1 mb-2">
                <TempDelta label="ENGINE" current={temps.engine.current} limit={temps.engine.limit} />
                <TempDelta label="ERS" current={temps.ers.current} limit={temps.ers.limit} />
            </div>

            {/* Brake Temps (Compact 2x2) */}
            <div className="grid grid-cols-4 gap-1">
                <TempDelta label="BFL" current={temps.brakeFL.current} limit={temps.brakeFL.limit} compact />
                <TempDelta label="BFR" current={temps.brakeFR.current} limit={temps.brakeFR.limit} compact />
                <TempDelta label="BRL" current={temps.brakeRL.current} limit={temps.brakeRL.limit} compact />
                <TempDelta label="BRR" current={temps.brakeRR.current} limit={temps.brakeRR.limit} compact />
            </div>
        </div>
    );
};

export default TempDeltaDisplay;
