"use client";

import React from 'react';
import { motion } from 'framer-motion';
import { LapTimeWithGhost } from '@/components/engineering/GhostComparison';

/**
 * StrategistWing - Zone D: Engineering Edition
 * 
 * Features:
 * - Strategy River (vertical timeline with alternatives)
 * - Rival Radar with Catch Rate arrows
 * - Pit Window Projector showing traffic exit
 * - Ghost Comparisons for lap times
 */

interface StrategistWingProps {
    currentLap: number;
    totalLaps: number;
    currentStrategy: {
        stops: number;
        pitLap: number;
        startCompound: string;
        nextCompound: string;
    };
    alternativeStrategies?: Array<{
        name: string;
        stops: number;
        pitLap: number;
        deltaTime: number;
    }>;
    rivalAhead?: {
        position: number;
        name?: string;
        gap: number;
        catchRate: number;
    };
    rivalBehind?: {
        position: number;
        name?: string;
        gap: number;
        catchRate: number;
    };
    overtakeProbability?: number;
    pitExitPosition?: number;
    pitExitBehind?: string;
    lastLapTime?: number;
    theoreticalBest?: number;
    rivalLapTime?: number;
    contextMode?: 'straight' | 'corner';
    // Added for moved widgets from PhysicsWing
    fuelPercent: number;
    aeroBalance: number;
    mgukDeploy: number;
    mgukClipping: boolean;
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
    titaniumWhite: '#ffffff',
};

const COMPOUND_COLORS: Record<string, string> = {
    SOFT: '#dc2626',
    MEDIUM: '#fbbf24',
    HARD: '#e5e5e5',
    INTERMEDIATE: '#22c55e',
    WET: '#3b82f6',
};

/**
 * Strategy River - Vertical timeline with alternative paths
 */
const StrategyRiver: React.FC<{
    currentLap: number;
    totalLaps: number;
    strategy: { stops: number; pitLap: number; startCompound: string; nextCompound: string };
    alternatives?: Array<{ name: string; stops: number; pitLap: number; deltaTime: number }>;
}> = ({ currentLap, totalLaps, strategy, alternatives = [] }) => {
    const progress = (currentLap / totalLaps) * 100;
    const pitProgress = (strategy.pitLap / totalLaps) * 100;

    return (
        <div className="p-2 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
            <div className="flex justify-between items-center mb-2">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">STRATEGY RIVER</span>
                <span className="text-xs font-bold font-rajdhani" style={{ color: COLORS.synapseCyan }}>
                    {strategy.stops} STOP{strategy.stops !== 1 ? 'S' : ''}
                </span>
            </div>

            {/* Vertical Timeline */}
            <div className="relative h-36 flex justify-center">
                {/* Alternative Strategy Ghost Lines */}
                {alternatives.map((alt, i) => (
                    <motion.div
                        key={alt.name}
                        className="absolute h-full"
                        style={{
                            left: `calc(50% + ${(i + 1) * 15}px)`,
                            width: 2,
                            background: `linear-gradient(180deg, ${COLORS.titaniumWhite}10 0%, ${COLORS.titaniumWhite}05 100%)`,
                        }}
                        animate={{ opacity: [0.15, 0.3, 0.15] }}
                        transition={{ duration: 2, repeat: Infinity, delay: i * 0.3 }}
                    >
                        {/* Alternative label */}
                        <div className="absolute -top-3 -translate-x-1/2 left-1/2">
                            <span className="text-[6px] text-titanium-grey">{alt.name}</span>
                        </div>
                        {/* Delta indicator */}
                        <div className="absolute bottom-0 -translate-x-1/2 left-1/2 text-[7px]"
                            style={{ color: alt.deltaTime > 0 ? COLORS.crimsonLaser : COLORS.thermalGreen }}>
                            {alt.deltaTime > 0 ? '+' : ''}{alt.deltaTime.toFixed(1)}s
                        </div>
                    </motion.div>
                ))}

                {/* Main Strategy Line */}
                <div className="relative w-1.5 h-full rounded-full overflow-hidden" style={{ background: 'rgba(255,255,255,0.1)' }}>
                    {/* First stint */}
                    <div
                        className="absolute top-0 left-0 right-0"
                        style={{
                            height: `${pitProgress}%`,
                            background: `linear-gradient(180deg, ${COMPOUND_COLORS[strategy.startCompound]} 0%, ${COMPOUND_COLORS[strategy.startCompound]}80 100%)`,
                            boxShadow: `0 0 8px ${COMPOUND_COLORS[strategy.startCompound]}40`,
                        }}
                    />

                    {/* Second stint */}
                    <div
                        className="absolute left-0 right-0 bottom-0"
                        style={{
                            height: `${100 - pitProgress}%`,
                            background: `linear-gradient(180deg, ${COMPOUND_COLORS[strategy.nextCompound]}80 0%, ${COMPOUND_COLORS[strategy.nextCompound]} 100%)`,
                        }}
                    />

                    {/* Current Position Marker */}
                    <motion.div
                        className="absolute left-1/2 -translate-x-1/2 w-4 h-4 rounded-full flex items-center justify-center z-20"
                        style={{
                            top: `${progress}%`,
                            background: COLORS.synapseCyan,
                            boxShadow: `0 0 12px ${COLORS.synapseCyan}`,
                            marginTop: '-8px',
                        }}
                        animate={{ scale: [1, 1.15, 1] }}
                        transition={{ duration: 1.5, repeat: Infinity }}
                    >
                        <div className="w-2 h-2 rounded-full bg-void" />
                    </motion.div>
                </div>

                {/* Pit Stop Marker */}
                {strategy.stops > 0 && (
                    <div className="absolute left-1/2 -translate-x-1/2 flex items-center z-10" style={{ top: `${pitProgress}%` }}>
                        <div className="absolute right-5 flex items-center gap-0.5">
                            <span className="text-[7px] text-titanium-grey">L{strategy.pitLap}</span>
                            <div className="w-2 h-px bg-white/20" />
                        </div>
                        <motion.div
                            className="w-2.5 h-2.5 rounded-sm"
                            style={{ background: COLORS.tungstenOrange, boxShadow: `0 0 8px ${COLORS.tungstenOrange}` }}
                            animate={{ scale: [1, 1.2, 1] }}
                            transition={{ duration: 1, repeat: Infinity }}
                        />
                        <div className="absolute left-5 flex items-center gap-0.5">
                            <div className="w-2 h-px bg-white/20" />
                            <span className="text-[7px] font-bold" style={{ color: COLORS.tungstenOrange }}>PIT</span>
                        </div>
                    </div>
                )}

                {/* Lap markers */}
                <div className="absolute left-0 top-0 h-full flex flex-col justify-between py-1 text-[6px] text-titanium-grey/50">
                    <span>L1</span>
                    <span>L{Math.round(totalLaps / 2)}</span>
                    <span>L{totalLaps}</span>
                </div>
            </div>

            {/* Laps to pit */}
            {strategy.stops > 0 && currentLap < strategy.pitLap && (
                <div className="mt-2 flex justify-between items-center px-1 py-1 rounded" style={{ background: 'rgba(0,0,0,0.3)' }}>
                    <span className="text-[8px] text-titanium-grey">LAPS TO PIT</span>
                    <motion.span
                        className="text-base font-bold font-rajdhani tabular-nums"
                        style={{ color: COLORS.synapseCyan }}
                    >
                        {Math.max(0, strategy.pitLap - currentLap)}
                    </motion.span>
                </div>
            )}
        </div>
    );
};

/**
 * Rival Radar with Catch Rate arrows
 */
const RivalRadar: React.FC<{
    rivalAhead?: { position: number; name?: string; gap: number; catchRate: number };
    rivalBehind?: { position: number; name?: string; gap: number; catchRate: number };
    overtakeProbability?: number;
}> = ({ rivalAhead, rivalBehind, overtakeProbability = 0 }) => {

    const getCatchRateDisplay = (rate: number, isBehindUs: boolean = false) => {
        const effectiveRate = isBehindUs ? -rate : rate;
        if (effectiveRate > 0.3) return { arrows: '▲▲', color: COLORS.thermalGreen, text: 'FAST' };
        if (effectiveRate > 0) return { arrows: '▲', color: COLORS.thermalGreen, text: 'CATCHING' };
        if (effectiveRate < -0.3) return { arrows: '▼▼', color: COLORS.crimsonLaser, text: 'FAST' };
        if (effectiveRate < 0) return { arrows: '▼', color: COLORS.crimsonLaser, text: 'LOSING' };
        return { arrows: '─', color: COLORS.titaniumWhite, text: 'STABLE' };
    };

    return (
        <div className="p-2 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
            <div className="flex justify-between items-center mb-2">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">RIVAL RADAR</span>
            </div>

            {/* Car Ahead */}
            {rivalAhead && (
                <motion.div className="mb-2 p-1.5 rounded" style={{ background: 'rgba(0,0,0,0.3)' }}>
                    <div className="flex justify-between items-center">
                        <div className="flex items-center gap-1">
                            <span className="text-[9px] font-bold" style={{ color: COLORS.crimsonLaser }}>P{rivalAhead.position}</span>
                            <span className="text-[7px] text-titanium-grey">{rivalAhead.name || 'AHEAD'}</span>
                        </div>
                        <span className="text-sm font-bold font-rajdhani tabular-nums" style={{ color: COLORS.crimsonLaser }}>
                            +{rivalAhead.gap.toFixed(3)}s
                        </span>
                    </div>
                    {/* Catch Rate */}
                    {(() => {
                        const { arrows, color, text } = getCatchRateDisplay(rivalAhead.catchRate);
                        return (
                            <div className="flex justify-between items-center mt-0.5">
                                <span className="text-[7px]" style={{ color }}>{text}</span>
                                <motion.span
                                    className="text-xs font-bold"
                                    style={{ color }}
                                    animate={{ y: rivalAhead.catchRate > 0 ? [-1, 0, -1] : [1, 0, 1] }}
                                    transition={{ duration: 0.4, repeat: Infinity }}
                                >
                                    {arrows}
                                </motion.span>
                            </div>
                        );
                    })()}
                </motion.div>
            )}

            {/* Your Position (Center) */}
            <div className="flex items-center justify-center my-2">
                <motion.div
                    className="w-6 h-6 rounded flex items-center justify-center text-[8px] font-bold"
                    style={{ background: COLORS.synapseCyan, boxShadow: `0 0 15px ${COLORS.synapseCyan}50` }}
                    animate={{ boxShadow: [`0 0 10px ${COLORS.synapseCyan}`, `0 0 20px ${COLORS.synapseCyan}`, `0 0 10px ${COLORS.synapseCyan}`] }}
                    transition={{ duration: 1.5, repeat: Infinity }}
                >
                    YOU
                </motion.div>
            </div>

            {/* Car Behind */}
            {rivalBehind && (
                <motion.div className="p-1.5 rounded" style={{ background: 'rgba(0,0,0,0.3)' }}>
                    <div className="flex justify-between items-center">
                        <div className="flex items-center gap-1">
                            <span className="text-[9px] font-bold" style={{ color: COLORS.thermalGreen }}>P{rivalBehind.position}</span>
                            <span className="text-[7px] text-titanium-grey">{rivalBehind.name || 'BEHIND'}</span>
                        </div>
                        <span className="text-sm font-bold font-rajdhani tabular-nums" style={{ color: COLORS.thermalGreen }}>
                            -{rivalBehind.gap.toFixed(3)}s
                        </span>
                    </div>
                    {/* Their Catch Rate (inverted logic - if they're catching us) */}
                    {(() => {
                        const { arrows, color, text } = getCatchRateDisplay(rivalBehind.catchRate, true);
                        return (
                            <div className="flex justify-between items-center mt-0.5">
                                <span className="text-[7px]" style={{ color }}>
                                    {rivalBehind.catchRate > 0 ? 'THEY CATCHING' : 'PULLING AWAY'}
                                </span>
                                <motion.span
                                    className="text-xs font-bold"
                                    style={{ color }}
                                    animate={{ y: rivalBehind.catchRate > 0 ? [1, 0, 1] : [-1, 0, -1] }}
                                    transition={{ duration: 0.4, repeat: Infinity }}
                                >
                                    {rivalBehind.catchRate > 0 ? '▼' : '▲'}
                                </motion.span>
                            </div>
                        );
                    })()}
                </motion.div>
            )}

            {/* Overtake Probability */}
            <div className="mt-2 p-1.5 rounded" style={{ background: 'rgba(0,0,0,0.3)' }}>
                <div className="flex justify-between items-center mb-1">
                    <span className="text-[8px] text-titanium-grey">OVERTAKE %</span>
                    <span className="text-xs font-bold font-rajdhani"
                        style={{ color: overtakeProbability > 50 ? COLORS.thermalGreen : COLORS.tungstenOrange }}>
                        {Math.round(overtakeProbability)}%
                    </span>
                </div>
                <div className="h-1.5 bg-black/50 rounded-full overflow-hidden">
                    <motion.div
                        className="h-full rounded-full"
                        style={{
                            background: overtakeProbability > 50
                                ? `linear-gradient(90deg, ${COLORS.thermalGreen}60, ${COLORS.thermalGreen})`
                                : `linear-gradient(90deg, ${COLORS.tungstenOrange}60, ${COLORS.tungstenOrange})`,
                        }}
                        animate={{ width: `${overtakeProbability}%` }}
                    />
                </div>
            </div>
        </div>
    );
};

/**
 * Pit Window Projector - Shows where you'll exit after pit
 */
const PitWindowProjector: React.FC<{
    pitExitPosition?: number;
    pitExitBehind?: string;
    currentPosition?: number;
}> = ({ pitExitPosition, pitExitBehind, currentPosition = 1 }) => {
    if (!pitExitPosition) return null;

    const positionLoss = pitExitPosition - currentPosition;
    const isGoodWindow = positionLoss <= 0;

    return (
        <div className="p-2 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
            <div className="flex justify-between items-center mb-2">
                <span className="text-[9px] font-medium tracking-widest text-titanium-grey">PIT WINDOW</span>
                <motion.span
                    className="text-[8px] font-bold px-1.5 py-0.5 rounded"
                    style={{
                        backgroundColor: isGoodWindow ? `${COLORS.thermalGreen}20` : `${COLORS.tungstenOrange}20`,
                        color: isGoodWindow ? COLORS.thermalGreen : COLORS.tungstenOrange,
                    }}
                >
                    {isGoodWindow ? 'CLEAR' : 'TRAFFIC'}
                </motion.span>
            </div>

            <div className="flex items-center justify-between">
                <div className="flex flex-col">
                    <span className="text-[7px] text-titanium-grey">EXIT POSITION</span>
                    <span className="text-lg font-bold font-rajdhani"
                        style={{ color: isGoodWindow ? COLORS.thermalGreen : COLORS.tungstenOrange }}>
                        P{pitExitPosition}
                    </span>
                </div>

                {pitExitBehind && (
                    <div className="flex flex-col text-right">
                        <span className="text-[7px] text-titanium-grey">BEHIND</span>
                        <span className="text-xs font-medium text-titanium-white">{pitExitBehind}</span>
                    </div>
                )}
            </div>

            {positionLoss > 0 && (
                <div className="mt-1 text-[8px]" style={{ color: COLORS.crimsonLaser }}>
                    ↓ Lose {positionLoss} position{positionLoss > 1 ? 's' : ''}
                </div>
            )}
        </div>
    );
};

const StrategistWing: React.FC<StrategistWingProps> = ({
    currentLap,
    totalLaps,
    currentStrategy,
    alternativeStrategies,
    rivalAhead,
    rivalBehind,
    overtakeProbability,
    pitExitPosition,
    pitExitBehind,
    lastLapTime,
    theoreticalBest,
    rivalLapTime,
    contextMode = 'straight',
    fuelPercent,
    aeroBalance,
    mgukDeploy,
    mgukClipping,
}) => {
    return (
        <motion.div
            className="h-full flex flex-col gap-2 p-2 overflow-y-auto scrollbar-thin"
            initial={{ x: 100, opacity: 0 }}
            animate={{
                x: 0,
                opacity: 1,
                scale: contextMode === 'straight' ? 1.02 : 1,
            }}
            transition={{ duration: 0.4 }}
        >
            {/* Section Header */}
            <div className="flex items-center gap-2">
                <div className="w-1.5 h-1.5 rounded-full bg-synapse-cyan animate-pulse" />
                <span className="text-[9px] font-semibold tracking-[0.2em] text-titanium-grey">STRATEGIST</span>
                {contextMode === 'straight' && (
                    <motion.span
                        className="text-[7px] px-1 py-0.5 rounded bg-synapse-cyan/20 text-synapse-cyan"
                    >
                        THINK
                    </motion.span>
                )}
            </div>

            {/* Lap Time with Ghost Comparison */}
            {lastLapTime && theoreticalBest && (
                <LapTimeWithGhost
                    currentLap={currentLap}
                    lastLapTime={lastLapTime}
                    theoreticalBest={theoreticalBest}
                    rivalTime={rivalLapTime}
                />
            )}

            {/* Strategy River */}
            <StrategyRiver
                currentLap={currentLap}
                totalLaps={totalLaps}
                strategy={currentStrategy}
                alternatives={alternativeStrategies}
            />

            {/* Pit Window Projector */}
            <PitWindowProjector
                pitExitPosition={pitExitPosition}
                pitExitBehind={pitExitBehind}
                currentPosition={rivalAhead ? rivalAhead.position + 1 : 1}
            />

            {/* Rival Radar */}
            <RivalRadar
                rivalAhead={rivalAhead}
                rivalBehind={rivalBehind}
                overtakeProbability={overtakeProbability}
            />

            {/* Aero Balance (moved from Physics) */}
            <div className="p-1.5 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
                <div className="flex justify-between items-center mb-1">
                    <span className="text-[9px] font-medium tracking-widest text-titanium-grey">AERO BALANCE</span>
                    <span className="text-xs font-bold font-rajdhani" style={{ color: COLORS.synapseCyan }}>
                        {aeroBalance.toFixed(1)}%
                    </span>
                </div>
                <div className="h-2 bg-black/50 rounded-full overflow-hidden relative">
                    <div className="absolute inset-0 flex justify-center">
                        <div className="w-px h-full bg-white/20" />
                    </div>
                    <motion.div
                        className="h-full rounded-full"
                        style={{ backgroundColor: COLORS.synapseCyan }}
                        animate={{ width: `${aeroBalance}%` }}
                    />
                </div>
                <div className="flex justify-between text-[7px] text-titanium-grey mt-0.5">
                    <span>FRONT</span>
                    <span>REAR</span>
                </div>
            </div>

            {/* Fuel (moved from Physics) */}
            <div className="p-1.5 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
                <div className="flex justify-between items-center mb-1">
                    <span className="text-[9px] font-medium tracking-widest text-titanium-grey">FUEL</span>
                    <span className="text-xs font-bold font-rajdhani" style={{ color: fuelPercent > 30 ? COLORS.synapseCyan : COLORS.tungstenOrange }}>
                        {Math.round(fuelPercent)}%
                    </span>
                </div>
                <div className="h-2 bg-black/50 rounded-full overflow-hidden">
                    <motion.div
                        className="h-full rounded-full"
                        style={{ backgroundColor: fuelPercent > 30 ? COLORS.synapseCyan : COLORS.tungstenOrange }}
                        animate={{ width: `${fuelPercent}%` }}
                    />
                </div>
            </div>

            {/* MGU-K Deploy (moved from Physics) */}
            <div className="p-1.5 rounded-lg" style={{ background: 'rgba(10,10,15,0.8)', border: '1px solid rgba(255,255,255,0.05)' }}>
                <div className="flex justify-between items-center mb-1">
                    <span className="text-[9px] font-medium tracking-widest text-titanium-grey">MGU-K DEPLOY</span>
                    <span className="text-xs font-bold font-rajdhani" style={{ color: mgukClipping ? COLORS.crimsonLaser : COLORS.thermalGreen }}>
                        {mgukDeploy.toFixed(1)} MJ
                    </span>
                </div>
                <div className="h-2 bg-black/50 rounded-full overflow-hidden">
                    <motion.div
                        className="h-full rounded-full"
                        style={{ backgroundColor: mgukClipping ? COLORS.crimsonLaser : COLORS.thermalGreen }}
                        animate={{ width: `${(mgukDeploy / 4) * 100}%` }}
                    />
                </div>
                {mgukClipping && (
                    <div className="text-[7px] mt-0.5" style={{ color: COLORS.crimsonLaser }}>
                        ⚠ CLIPPING
                    </div>
                )}
            </div>
        </motion.div>
    );
};

export default StrategistWing;
