"use client";

import React from 'react';
import { motion } from 'framer-motion';
import { useSmoothedValue } from '@/hooks/useSmoothing';

interface PhysicsWingProps {
    tires: {
        fl: { surfaceTemp: number; carcassTemp: number; wear: number };
        fr: { surfaceTemp: number; carcassTemp: number; wear: number };
        rl: { surfaceTemp: number; carcassTemp: number; wear: number };
        rr: { surfaceTemp: number; carcassTemp: number; wear: number };
    };
    compound: 'SOFT' | 'MEDIUM' | 'HARD' | 'INTERMEDIATE' | 'WET';
    ersPercent: number;
    ersMode: 'deploy' | 'balanced' | 'harvest';
    fuelPercent: number;
    brakeBias: number;
    aeroBalance: number;
    aeroMode: 'x-mode' | 'z-mode' | 'balanced';
    drs: boolean;
    mgukDeploy: number;
    mgukClipping: boolean;
    rideHeights: { fl: number[]; fr: number[]; rl: number[]; rr: number[] };
    temps: {
        engine: { current: number; limit: number };
        ers: { current: number; limit: number };
        brakeFL: { current: number; limit: number };
        brakeFR: { current: number; limit: number };
        brakeRL: { current: number; limit: number };
        brakeRR: { current: number; limit: number };
    };
    contextMode?: 'straight' | 'corner';
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
};

const COMPOUND_COLORS: Record<string, string> = {
    SOFT: '#dc2626',
    MEDIUM: '#fbbf24',
    HARD: '#e5e5e5',
    INTERMEDIATE: '#22c55e',
    WET: '#3b82f6',
};

const getTempColor = (temp: number): string => {
    if (temp < 70) return '#3b82f6';
    if (temp < 85) return '#22c55e';
    if (temp < 100) return '#facc15';
    if (temp < 110) return '#ff9f1c';
    return '#ff0055';
};

const PhysicsWing: React.FC<PhysicsWingProps> = ({
    tires,
    compound,
    ersPercent,
    ersMode,
    fuelPercent,
    brakeBias,
    aeroBalance,
    mgukDeploy,
    mgukClipping,
    temps,
    contextMode = 'straight',
}) => {
    const isCornerMode = contextMode === 'corner';

    return (
        <motion.div
            className="h-full flex flex-col gap-2 p-2 overflow-hidden"
            initial={{ x: -100, opacity: 0 }}
            animate={{ x: 0, opacity: 1, scale: isCornerMode ? 1.02 : 1 }}
            transition={{ duration: 0.4 }}
        >
            {/* Header */}
            <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                    <motion.div
                        className="w-2 h-2 rounded-full bg-crimson-laser"
                        animate={{ scale: [1, 1.2, 1], opacity: [1, 0.7, 1] }}
                        transition={{ duration: 2, repeat: Infinity }}
                    />
                    <span className="text-xs font-bold tracking-wider text-titanium-grey">PHYSICS</span>
                </div>
                <div className="px-3 py-1 rounded font-bold text-sm" style={{ background: COMPOUND_COLORS[compound], color: compound === 'SOFT' || compound === 'WET' ? '#fff' : '#000' }}>
                    {compound}
                </div>
            </div>

            {/* Tires 2x2 - ENHANCED WITH WEAR RINGS, TRENDS, GLOWS */}
            <div className="grid grid-cols-2 gap-2">
                {[
                    { pos: 'FL', ...tires.fl },
                    { pos: 'FR', ...tires.fr },
                    { pos: 'RL', ...tires.rl },
                    { pos: 'RR', ...tires.rr },
                ].map(({ pos, surfaceTemp, carcassTemp, wear }) => {
                    // Smooth temperature values for better readability
                    const sTemp = Math.round(useSmoothedValue(surfaceTemp, 5));
                    const cTemp = Math.round(useSmoothedValue(carcassTemp, 5));
                    const smoothWear = Math.round(useSmoothedValue(wear, 3));
                    const sColor = getTempColor(sTemp);
                    const cColor = getTempColor(cTemp);
                    const tempDiff = sTemp - cTemp;
                    const issue = tempDiff > 10 ? 'BLISTER' : tempDiff < -5 ? 'GRAIN' : null;
                    const isCritical = sTemp > 110 || cTemp > 110;

                    return (
                        <motion.div
                            key={pos}
                            className="flex flex-col items-center p-2 rounded"
                            style={{
                                background: 'rgba(10,10,15,0.9)',
                                border: issue ? `2px solid ${issue === 'BLISTER' ? COLORS.crimsonLaser : COLORS.synapseCyan}` : '1px solid rgba(255,255,255,0.1)',
                                boxShadow: isCritical ? `0 0 15px ${COLORS.crimsonLaser}40` : 'none'
                            }}
                            animate={isCritical ? { boxShadow: [`0 0 10px ${COLORS.crimsonLaser}40`, `0 0 20px ${COLORS.crimsonLaser}60`, `0 0 10px ${COLORS.crimsonLaser}40`] } : {}}
                            transition={{ duration: 1.5, repeat: Infinity }}
                        >
                            <div className="flex items-center justify-between w-full mb-1">
                                <span className="text-xs font-bold text-titanium-grey">{pos}</span>
                                <span className="text-[9px] font-bold px-1.5 py-0.5 rounded" style={{ background: wear > 70 ? COLORS.crimsonLaser + '30' : COLORS.thermalGreen + '30', color: wear > 70 ? COLORS.crimsonLaser : COLORS.thermalGreen }}>
                                    {Math.round(wear)}%
                                </span>
                            </div>

                            <div className="relative w-14 h-14 mb-2">
                                {/* Wear Ring */}
                                <svg className="absolute inset-0" viewBox="0 0 56 56" style={{ transform: 'rotate(-90deg)' }}>
                                    <circle cx="28" cy="28" r="26" fill="none" stroke="rgba(255,255,255,0.1)" strokeWidth="2" />
                                    <motion.circle
                                        cx="28" cy="28" r="26"
                                        fill="none"
                                        stroke={wear > 70 ? COLORS.crimsonLaser : COLORS.thermalGreen}
                                        strokeWidth="2"
                                        strokeDasharray={163}
                                        initial={{ strokeDashoffset: 163 }}
                                        animate={{ strokeDashoffset: 163 * (1 - wear / 100) }}
                                        transition={{ duration: 1, ease: 'easeOut' }}
                                    />
                                </svg>

                                <svg className="absolute inset-0" viewBox="0 0 56 56">
                                    <circle cx="28" cy="28" r="24" fill="none" stroke={sColor} strokeWidth="3" style={{ filter: `drop-shadow(0 0 4px ${sColor})` }} />
                                    <circle cx="28" cy="28" r="15" fill="none" stroke={cColor} strokeWidth="2.5" opacity="0.7" />
                                    <circle cx="28" cy="28" r="6" fill={COMPOUND_COLORS[compound]} />
                                </svg>

                                {isCritical && (
                                    <motion.div
                                        className="absolute inset-0 rounded-full"
                                        style={{ border: `2px solid ${COLORS.crimsonLaser}` }}
                                        animate={{ scale: [1, 1.15, 1], opacity: [0.7, 0.3, 0.7] }}
                                        transition={{ duration: 1.5, repeat: Infinity }}
                                    />
                                )}
                            </div>

                            <div className="flex gap-2 text-sm font-bold mb-1 items-center">
                                <div className="flex items-center gap-0.5">
                                    <span style={{ color: sColor }}>S:{sTemp}°</span>
                                    {tempDiff > 5 && <span className="text-[10px]" style={{ color: COLORS.crimsonLaser }}>↑</span>}
                                    {tempDiff < -5 && <span className="text-[10px]" style={{ color: COLORS.synapseCyan }}>↓</span>}
                                </div>
                                <span className="text-titanium-grey/40">|</span>
                                <span style={{ color: cColor }}>C:{cTemp}°</span>
                            </div>

                            {issue && (
                                <motion.span
                                    className="text-[9px] font-bold px-2 py-0.5 rounded"
                                    style={{ background: issue === 'BLISTER' ? COLORS.crimsonLaser + '30' : COLORS.synapseCyan + '30', color: issue === 'BLISTER' ? COLORS.crimsonLaser : COLORS.synapseCyan }}
                                    animate={{ opacity: [0.7, 1, 0.7] }}
                                    transition={{ duration: 0.8, repeat: Infinity }}
                                >
                                    ⚠ {issue}
                                </motion.span>
                            )}
                        </motion.div>
                    );
                })}
            </div>

            {/* Brake Bias - GRADIENT BAR */}
            <div className="p-2 rounded" style={{ background: 'rgba(10,10,15,0.9)', border: '1px solid rgba(255,255,255,0.1)' }}>
                <div className="flex justify-between items-center mb-2">
                    <span className="text-xs font-bold text-titanium-grey">BRAKE BIAS</span>
                    <span className="text-lg font-black font-rajdhani" style={{ color: COLORS.crimsonLaser }}>{Math.round(brakeBias)}%</span>
                </div>
                <div className="h-2.5 bg-black/60 rounded-full overflow-hidden relative">
                    <div className="absolute inset-0 flex"><div className="flex-1 border-r border-white/20" /></div>
                    <motion.div
                        className="h-full rounded-full"
                        style={{ background: `linear-gradient(90deg, ${COLORS.crimsonLaser}80, ${COLORS.crimsonLaser})`, boxShadow: `0 0 10px ${COLORS.crimsonLaser}60` }}
                        animate={{ width: `${brakeBias}%` }}
                        transition={{ duration: 0.3 }}
                    />
                </div>
                <div className="flex justify-between text-[9px] text-titanium-grey/60 mt-1">
                    <span>FRONT {Math.round(brakeBias)}%</span>
                    <span>REAR {Math.round(100 - brakeBias)}%</span>
                </div>
            </div>

            {/* ERS - GRADIENT + SHIMMER */}
            <div className="p-2 rounded" style={{ background: 'rgba(10,10,15,0.9)', border: '1px solid rgba(255,255,255,0.1)' }}>
                <div className="flex justify-between items-center mb-2">
                    <span className="text-xs font-bold text-titanium-grey">ENERGY</span>
                    <div className="flex items-center gap-2">
                        <motion.span
                            className="text-[10px] font-bold px-2 py-0.5 rounded"
                            style={{ background: COLORS.thermalGreen + '25', color: COLORS.thermalGreen }}
                            animate={{ boxShadow: [`0 0 0px ${COLORS.thermalGreen}40`, `0 0 8px ${COLORS.thermalGreen}40`, `0 0 0px ${COLORS.thermalGreen}40`] }}
                            transition={{ duration: 2, repeat: Infinity }}
                        >
                            {ersMode.toUpperCase()}
                        </motion.span>
                        <span className="text-lg font-black font-rajdhani" style={{ color: COLORS.thermalGreen }}>{Math.round(ersPercent)}%</span>
                    </div>
                </div>
                <div className="h-2.5 bg-black/60 rounded-full overflow-hidden">
                    <motion.div
                        className="h-full rounded-full"
                        style={{ background: `linear-gradient(90deg, ${COLORS.thermalGreen}70, ${COLORS.thermalGreen})`, boxShadow: `0 0 10px ${COLORS.thermalGreen}60` }}
                        animate={{ width: `${ersPercent}%` }}
                        transition={{ duration: 0.3 }}
                    />
                </div>
            </div>

            {/* MGU-K, Aero, Fuel - STATUS ICONS */}
            <div className="grid grid-cols-3 gap-2">
                <div className="p-2 rounded text-center" style={{ background: 'rgba(10,10,15,0.9)', border: '1px solid rgba(255,255,255,0.1)' }}>
                    <div className="text-[10px] text-titanium-grey/70 mb-1">⚡ MGU-K</div>
                    <div className="text-base font-black font-rajdhani" style={{ color: mgukClipping ? COLORS.crimsonLaser : COLORS.thermalGreen }}>
                        {mgukDeploy.toFixed(1)} MJ
                    </div>
                    {mgukClipping && <div className="text-[8px] font-bold mt-0.5" style={{ color: COLORS.crimsonLaser }}>⚠ CLIP</div>}
                </div>
                <div className="p-2 rounded text-center" style={{ background: 'rgba(10,10,15,0.9)', border: '1px solid rgba(255,255,255,0.1)' }}>
                    <div className="text-[10px] text-titanium-grey/70 mb-1">🏎 AERO</div>
                    <div className="text-base font-black font-rajdhani" style={{ color: COLORS.synapseCyan }}>
                        {Math.round(aeroBalance)}%
                    </div>
                    <div className="text-[8px] text-titanium-grey/50 mt-0.5">F{Math.round(aeroBalance)} R{Math.round(100 - aeroBalance)}</div>
                </div>
                <div className="p-2 rounded text-center" style={{ background: 'rgba(10,10,15,0.9)', border: '1px solid rgba(255,255,255,0.1)' }}>
                    <div className="text-[10px] text-titanium-grey/70 mb-1">⛽ FUEL</div>
                    <div className="text-base font-black font-rajdhani" style={{ color: fuelPercent > 30 ? COLORS.synapseCyan : COLORS.tungstenOrange }}>
                        {Math.round(fuelPercent)}%
                    </div>
                    {fuelPercent < 20 && <div className="text-[8px] font-bold mt-0.5" style={{ color: COLORS.crimsonLaser }}>⚠ LOW</div>}
                </div>
            </div>

            {/* Critical Temps - GLOWING DISPLAYS */}
            <div className="grid grid-cols-2 gap-2">
                <motion.div
                    className="p-2 rounded"
                    style={{ background: 'rgba(10,10,15,0.9)', border: temps.engine.current > temps.engine.limit * 0.9 ? `2px solid ${COLORS.crimsonLaser}` : '1px solid rgba(255,255,255,0.1)' }}
                    animate={temps.engine.current > temps.engine.limit * 0.9 ? { boxShadow: [`0 0 0px ${COLORS.crimsonLaser}60`, `0 0 15px ${COLORS.crimsonLaser}60`, `0 0 0px ${COLORS.crimsonLaser}60`] } : {}}
                    transition={{ duration: 1.5, repeat: Infinity }}
                >
                    <div className="text-[10px] text-titanium-grey/70 mb-1">🔥 ENGINE</div>
                    <div className="text-3xl font-black font-rajdhani" style={{ color: temps.engine.current > temps.engine.limit * 0.9 ? COLORS.crimsonLaser : COLORS.thermalGreen }}>
                        {Math.round(temps.engine.current)}°
                    </div>
                    <div className="text-[9px] text-titanium-grey/50 mt-1">Limit: {Math.round(temps.engine.limit)}°</div>
                </motion.div>
                <motion.div
                    className="p-2 rounded"
                    style={{ background: 'rgba(10,10,15,0.9)', border: temps.ers.current > temps.ers.limit * 0.9 ? `2px solid ${COLORS.crimsonLaser}` : '1px solid rgba(255,255,255,0.1)' }}
                    animate={temps.ers.current > temps.ers.limit * 0.9 ? { boxShadow: [`0 0 0px ${COLORS.crimsonLaser}60`, `0 0 15px ${COLORS.crimsonLaser}60`, `0 0 0px ${COLORS.crimsonLaser}60`] } : {}}
                    transition={{ duration: 1.5, repeat: Infinity }}
                >
                    <div className="text-[10px] text-titanium-grey/70 mb-1">⚡ ERS</div>
                    <div className="text-3xl font-black font-rajdhani" style={{ color: temps.ers.current > temps.ers.limit * 0.9 ? COLORS.crimsonLaser : COLORS.thermalGreen }}>
                        {Math.round(temps.ers.current)}°
                    </div>
                    <div className="text-[9px] text-titanium-grey/50 mt-1">Limit: {Math.round(temps.ers.limit)}°</div>
                </motion.div>
            </div>

            {/* Brake Temps - ANIMATED BACKGROUNDS */}
            <div className="p-2 rounded" style={{ background: 'rgba(10,10,15,0.9)', border: '1px solid rgba(255,255,255,0.1)' }}>
                <div className="text-xs font-bold text-titanium-grey mb-2">🛑 BRAKE TEMPS</div>
                <div className="grid grid-cols-2 gap-2">
                    {[
                        { label: 'FL', temp: Math.round(temps.brakeFL.current) },
                        { label: 'FR', temp: Math.round(temps.brakeFR.current) },
                        { label: 'RL', temp: Math.round(temps.brakeRL.current) },
                        { label: 'RR', temp: Math.round(temps.brakeRR.current) },
                    ].map(({ label, temp }) => {
                        const isCritical = temp > 800;
                        const isHot = temp > 700;
                        const color = isCritical ? COLORS.crimsonLaser : isHot ? COLORS.tungstenOrange : COLORS.thermalGreen;

                        return (
                            <motion.div
                                key={label}
                                className="flex items-center justify-between px-2 py-1.5 rounded"
                                style={{ background: isCritical ? 'rgba(255,0,85,0.15)' : 'rgba(0,0,0,0.4)', border: isCritical ? `1px solid ${COLORS.crimsonLaser}` : 'none' }}
                                animate={isCritical ? { backgroundColor: ['rgba(255,0,85,0.15)', 'rgba(255,0,85,0.25)', 'rgba(255,0,85,0.15)'] } : {}}
                                transition={{ duration: 1.5, repeat: Infinity }}
                            >
                                <span className="text-[10px] font-bold text-titanium-grey">{label}</span>
                                <div className="flex items-center gap-1">
                                    <span className="text-base font-black font-rajdhani" style={{ color }}>
                                        {temp}°
                                    </span>
                                    {isCritical && <span className="text-xs" style={{ color: COLORS.crimsonLaser }}>⚠</span>}
                                </div>
                            </motion.div>
                        );
                    })}
                </div>
            </div>
        </motion.div>
    );
};

export default PhysicsWing;
