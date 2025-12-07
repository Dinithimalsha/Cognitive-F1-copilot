"use client";

import React, { Suspense, useRef, useMemo } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, PerspectiveCamera } from '@react-three/drei';
import { motion } from 'framer-motion';
import * as THREE from 'three';

/**
 * NeuralCore - Zone B: The "Glass Brain" visualization
 * 
 * F1 2024 Accurate Dimensions (scaled 0.18x for display):
 * - Total Length: 5.6m → 1.0 units
 * - Width: 2.0m → 0.36 units  
 * - Wheelbase: 3.6m → 0.65 units
 * - Front Wing: 1.8m → 0.32 units
 * - Rear Wing: 1.05m → 0.19 units
 */

interface NeuralCoreProps {
    speed: number;
    throttle: number;
    brake: number;
    steering: number;
    drs: boolean;
    gForce: { lateral: number; longitudinal: number };
    tireTemps: { fl: number; fr: number; rl: number; rr: number };
    brakeZone?: boolean;
}

const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
    // Team livery accent colors
    primaryLivery: '#1e3a5f',    // Deep blue
    accentLivery: '#00f0ff',     // Cyan accent
    highlightLivery: '#e0e0e0',  // Silver/white highlights
};

// Scale factor: 1 unit = ~5.6m (car length)
// Optimized for compact dashboard view - zoomed out
const SCALE = 0.10;

/**
 * F1 Wheel with proper orientation and temperature glow
 */
const F1Wheel: React.FC<{
    position: [number, number, number];
    temp: number;
    isRear?: boolean;
    speed: number;
}> = ({ position, temp, isRear = false, speed }) => {
    const wheelRef = useRef<THREE.Group>(null);

    const tempColor = useMemo(() => {
        if (temp < 70) return new THREE.Color('#3b82f6');
        if (temp < 85) return new THREE.Color('#22c55e');
        if (temp < 100) return new THREE.Color('#facc15');
        if (temp < 110) return new THREE.Color('#ff9f1c');
        return new THREE.Color('#ff0055');
    }, [temp]);

    // F1 18" wheels: ~457mm diameter, ~305mm wide rear, ~270mm wide front
    const wheelRadius = 0.457 * SCALE;
    const wheelWidth = isRear ? 0.305 * SCALE : 0.270 * SCALE;

    useFrame(() => {
        if (wheelRef.current) {
            wheelRef.current.rotation.x += (speed / 60) * 0.08;
        }
    });

    return (
        <group position={position}>
            <group ref={wheelRef} rotation={[0, 0, Math.PI / 2]}>
                {/* Tire rubber */}
                <mesh>
                    <cylinderGeometry args={[wheelRadius, wheelRadius, wheelWidth, 32]} />
                    <meshStandardMaterial color="#1a1a1a" roughness={0.9} metalness={0.1} />
                </mesh>

                {/* Temperature glow rings on sides */}
                <mesh position={[0, wheelWidth / 2 + 0.001, 0]}>
                    <ringGeometry args={[wheelRadius * 0.55, wheelRadius * 0.95, 32]} />
                    <meshStandardMaterial
                        color={tempColor} emissive={tempColor}
                        emissiveIntensity={0.6} side={THREE.DoubleSide}
                    />
                </mesh>
                <mesh position={[0, -wheelWidth / 2 - 0.001, 0]}>
                    <ringGeometry args={[wheelRadius * 0.55, wheelRadius * 0.95, 32]} />
                    <meshStandardMaterial
                        color={tempColor} emissive={tempColor}
                        emissiveIntensity={0.6} side={THREE.DoubleSide}
                    />
                </mesh>

                {/* Rim */}
                <mesh>
                    <cylinderGeometry args={[wheelRadius * 0.55, wheelRadius * 0.55, wheelWidth * 0.9, 5]} />
                    <meshStandardMaterial color="#404040" metalness={0.9} roughness={0.2} />
                </mesh>

                {/* Center locknut */}
                <mesh>
                    <cylinderGeometry args={[wheelRadius * 0.12, wheelRadius * 0.12, wheelWidth * 1.1, 6]} />
                    <meshStandardMaterial color="#ff0000" metalness={0.7} roughness={0.3} />
                </mesh>
            </group>

            <pointLight color={tempColor} intensity={0.4} distance={0.3} />
        </group>
    );
};

/**
 * F1 Car Body with accurate 2024 proportions and visible livery
 */
const F1CarBody: React.FC<{ drs: boolean }> = ({ drs }) => {
    // All dimensions scaled from real F1 2024 specs
    const carLength = 5.6 * SCALE;      // ~1.0 units
    const carWidth = 2.0 * SCALE;       // ~0.36 units
    const wheelbase = 3.6 * SCALE;      // ~0.65 units
    const frontWingWidth = 1.8 * SCALE; // ~0.32 units
    const rearWingWidth = 1.05 * SCALE; // ~0.19 units

    return (
        <group>
            {/* === FLOOR / UNDERTRAY (Ground effect floor) === */}
            <mesh position={[0, 0.01 * SCALE, 0]}>
                <boxGeometry args={[carWidth * 0.9, 0.03 * SCALE, carLength * 0.85]} />
                <meshStandardMaterial color="#1a1a1a" metalness={0.3} roughness={0.7} />
            </mesh>

            {/* === MONOCOQUE (Main chassis) === */}
            <mesh position={[0, 0.12 * SCALE, wheelbase * 0.15]}>
                <boxGeometry args={[0.6 * SCALE, 0.22 * SCALE, 1.4 * SCALE]} />
                <meshStandardMaterial color={COLORS.primaryLivery} metalness={0.5} roughness={0.4} />
            </mesh>

            {/* === NOSE SECTION === */}
            {/* Long nose cone */}
            <mesh position={[0, 0.1 * SCALE, wheelbase * 0.6]}>
                <boxGeometry args={[0.35 * SCALE, 0.14 * SCALE, 1.0 * SCALE]} />
                <meshStandardMaterial color={COLORS.primaryLivery} metalness={0.5} roughness={0.4} />
            </mesh>
            {/* Nose tip */}
            <mesh position={[0, 0.08 * SCALE, carLength * 0.48]} rotation={[-Math.PI / 10, 0, 0]}>
                <coneGeometry args={[0.08 * SCALE, 0.3 * SCALE, 6]} />
                <meshStandardMaterial color={COLORS.primaryLivery} metalness={0.5} roughness={0.4} />
            </mesh>

            {/* === COCKPIT & HALO === */}
            {/* Cockpit opening */}
            <mesh position={[0, 0.22 * SCALE, wheelbase * 0.2]}>
                <boxGeometry args={[0.5 * SCALE, 0.08 * SCALE, 0.7 * SCALE]} />
                <meshStandardMaterial color="#000000" metalness={0.1} roughness={0.9} />
            </mesh>
            {/* Halo main hoop */}
            <mesh position={[0, 0.32 * SCALE, wheelbase * 0.25]} rotation={[0, 0, 0]}>
                <torusGeometry args={[0.22 * SCALE, 0.025 * SCALE, 8, 16, Math.PI]} />
                <meshStandardMaterial color="#606060" metalness={0.9} roughness={0.1} />
            </mesh>
            {/* Halo center column */}
            <mesh position={[0, 0.26 * SCALE, wheelbase * 0.38]} rotation={[Math.PI / 5, 0, 0]}>
                <boxGeometry args={[0.04 * SCALE, 0.18 * SCALE, 0.04 * SCALE]} />
                <meshStandardMaterial color="#606060" metalness={0.9} roughness={0.1} />
            </mesh>

            {/* === AIRBOX (Above driver's head) === */}
            <mesh position={[0, 0.38 * SCALE, wheelbase * 0.1]}>
                <boxGeometry args={[0.25 * SCALE, 0.18 * SCALE, 0.35 * SCALE]} />
                <meshStandardMaterial color={COLORS.primaryLivery} metalness={0.5} roughness={0.4} />
            </mesh>

            {/* === SIDEPODS === */}
            {/* Left sidepod */}
            <mesh position={[-0.42 * SCALE, 0.1 * SCALE, 0]}>
                <boxGeometry args={[0.4 * SCALE, 0.18 * SCALE, 1.2 * SCALE]} />
                <meshStandardMaterial color={COLORS.primaryLivery} metalness={0.5} roughness={0.4} />
            </mesh>
            {/* Right sidepod */}
            <mesh position={[0.42 * SCALE, 0.1 * SCALE, 0]}>
                <boxGeometry args={[0.4 * SCALE, 0.18 * SCALE, 1.2 * SCALE]} />
                <meshStandardMaterial color={COLORS.primaryLivery} metalness={0.5} roughness={0.4} />
            </mesh>
            {/* Sidepod accent stripes */}
            <mesh position={[-0.42 * SCALE, 0.2 * SCALE, 0]}>
                <boxGeometry args={[0.41 * SCALE, 0.02 * SCALE, 1.0 * SCALE]} />
                <meshStandardMaterial color={COLORS.accentLivery} emissive={COLORS.accentLivery} emissiveIntensity={0.3} />
            </mesh>
            <mesh position={[0.42 * SCALE, 0.2 * SCALE, 0]}>
                <boxGeometry args={[0.41 * SCALE, 0.02 * SCALE, 1.0 * SCALE]} />
                <meshStandardMaterial color={COLORS.accentLivery} emissive={COLORS.accentLivery} emissiveIntensity={0.3} />
            </mesh>

            {/* === ENGINE COVER === */}
            <mesh position={[0, 0.2 * SCALE, -wheelbase * 0.25]}>
                <boxGeometry args={[0.5 * SCALE, 0.18 * SCALE, 1.0 * SCALE]} />
                <meshStandardMaterial color={COLORS.primaryLivery} metalness={0.5} roughness={0.4} />
            </mesh>
            {/* Engine cover spine accent */}
            <mesh position={[0, 0.295 * SCALE, -wheelbase * 0.25]}>
                <boxGeometry args={[0.08 * SCALE, 0.02 * SCALE, 0.9 * SCALE]} />
                <meshStandardMaterial color={COLORS.highlightLivery} metalness={0.7} roughness={0.3} />
            </mesh>

            {/* === FRONT WING (1.8m width) === */}
            <group position={[0, 0.04 * SCALE, carLength * 0.45]}>
                {/* Main plane */}
                <mesh>
                    <boxGeometry args={[frontWingWidth, 0.015 * SCALE, 0.25 * SCALE]} />
                    <meshStandardMaterial color={COLORS.primaryLivery} metalness={0.4} roughness={0.5} />
                </mesh>
                {/* Flap elements */}
                <mesh position={[0, 0.04 * SCALE, -0.05 * SCALE]} rotation={[0.25, 0, 0]}>
                    <boxGeometry args={[frontWingWidth * 0.9, 0.01 * SCALE, 0.08 * SCALE]} />
                    <meshStandardMaterial color={COLORS.primaryLivery} />
                </mesh>
                <mesh position={[0, 0.07 * SCALE, -0.08 * SCALE]} rotation={[0.35, 0, 0]}>
                    <boxGeometry args={[frontWingWidth * 0.85, 0.01 * SCALE, 0.06 * SCALE]} />
                    <meshStandardMaterial color={COLORS.primaryLivery} />
                </mesh>
                {/* Endplates */}
                <mesh position={[-frontWingWidth / 2 + 0.01, 0.05 * SCALE, 0]}>
                    <boxGeometry args={[0.02 * SCALE, 0.12 * SCALE, 0.3 * SCALE]} />
                    <meshStandardMaterial color={COLORS.accentLivery} emissive={COLORS.accentLivery} emissiveIntensity={0.2} />
                </mesh>
                <mesh position={[frontWingWidth / 2 - 0.01, 0.05 * SCALE, 0]}>
                    <boxGeometry args={[0.02 * SCALE, 0.12 * SCALE, 0.3 * SCALE]} />
                    <meshStandardMaterial color={COLORS.accentLivery} emissive={COLORS.accentLivery} emissiveIntensity={0.2} />
                </mesh>
            </group>

            {/* === REAR WING (1.05m width) === */}
            <group position={[0, 0.42 * SCALE, -carLength * 0.42]}>
                {/* DRS flap (movable) */}
                <mesh rotation={[drs ? -0.05 : 0.18, 0, 0]}>
                    <boxGeometry args={[rearWingWidth, 0.012 * SCALE, 0.18 * SCALE]} />
                    <meshStandardMaterial
                        color={drs ? COLORS.thermalGreen : COLORS.primaryLivery}
                        emissive={drs ? COLORS.thermalGreen : "#000000"}
                        emissiveIntensity={drs ? 0.5 : 0}
                    />
                </mesh>
                {/* Beam wing */}
                <mesh position={[0, -0.1 * SCALE, 0.03 * SCALE]}>
                    <boxGeometry args={[rearWingWidth * 0.9, 0.01 * SCALE, 0.1 * SCALE]} />
                    <meshStandardMaterial color={COLORS.primaryLivery} />
                </mesh>
                {/* Endplates */}
                <mesh position={[-rearWingWidth / 2, -0.04 * SCALE, 0]}>
                    <boxGeometry args={[0.015 * SCALE, 0.18 * SCALE, 0.22 * SCALE]} />
                    <meshStandardMaterial color={COLORS.highlightLivery} metalness={0.6} roughness={0.4} />
                </mesh>
                <mesh position={[rearWingWidth / 2, -0.04 * SCALE, 0]}>
                    <boxGeometry args={[0.015 * SCALE, 0.18 * SCALE, 0.22 * SCALE]} />
                    <meshStandardMaterial color={COLORS.highlightLivery} metalness={0.6} roughness={0.4} />
                </mesh>
                {drs && <pointLight color={COLORS.thermalGreen} intensity={1.5} distance={0.5} />}
            </group>

            {/* === REAR DIFFUSER === */}
            <mesh position={[0, 0.02 * SCALE, -carLength * 0.45]} rotation={[0.2, 0, 0]}>
                <boxGeometry args={[carWidth * 0.7, 0.02 * SCALE, 0.2 * SCALE]} />
                <meshStandardMaterial color="#1a1a1a" />
            </mesh>

            {/* === REAR LIGHT (Rain light) === */}
            <mesh position={[0, 0.12 * SCALE, -carLength * 0.48]}>
                <boxGeometry args={[0.08 * SCALE, 0.03 * SCALE, 0.02 * SCALE]} />
                <meshStandardMaterial color="#ff0000" emissive="#ff0000" emissiveIntensity={0.8} />
            </mesh>
        </group>
    );
};

/**
 * Lidar Foresight Rays
 */
const LidarRays: React.FC<{ brakeZone: boolean }> = ({ brakeZone }) => {
    const raysRef = useRef<THREE.Group>(null);
    const rayColor = brakeZone ? COLORS.crimsonLaser : COLORS.thermalGreen;

    useFrame(({ clock }) => {
        if (raysRef.current) {
            raysRef.current.scale.z = 1 + Math.sin(clock.getElapsedTime() * 4) * 0.12;
        }
    });

    return (
        <group ref={raysRef} position={[0, 0.05, 5.6 * SCALE * 0.5]}>
            {[-0.12, -0.06, 0, 0.06, 0.12].map((x, i) => (
                <mesh key={i} position={[x, 0, 0.4]} rotation={[Math.PI / 2, 0, 0]}>
                    <cylinderGeometry args={[0.003, 0.003, 0.8, 4]} />
                    <meshBasicMaterial color={rayColor} transparent opacity={0.65} />
                </mesh>
            ))}
            <pointLight position={[0, 0, 0.8]} color={rayColor} intensity={0.6} distance={1} />
        </group>
    );
};

/**
 * G-Force Reticle Overlay
 */
const GForceReticle: React.FC<{ gForce: { lateral: number; longitudinal: number } }> = ({ gForce }) => {
    const maxG = 5;
    const x = Math.max(-1, Math.min(1, gForce.lateral / maxG)) * 22;
    const y = Math.max(-1, Math.min(1, gForce.longitudinal / maxG)) * 22;

    return (
        <div className="absolute top-3 right-3 w-14 h-14">
            <svg className="w-full h-full" viewBox="0 0 56 56">
                <circle cx="28" cy="28" r="26" fill="none" stroke="rgba(255,255,255,0.15)" strokeWidth="1" />
                <circle cx="28" cy="28" r="17" fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth="1" />
                <line x1="28" y1="4" x2="28" y2="52" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
                <line x1="4" y1="28" x2="52" y2="28" stroke="rgba(255,255,255,0.1)" strokeWidth="1" />
                <motion.circle
                    cx={28 + x} cy={28 - y} r="3.5"
                    fill={COLORS.synapseCyan}
                    animate={{ cx: 28 + x, cy: 28 - y }}
                    transition={{ duration: 0.05 }}
                    style={{ filter: `drop-shadow(0 0 4px ${COLORS.synapseCyan})` }}
                />
            </svg>
            <div className="absolute -bottom-2 left-1/2 -translate-x-1/2 text-[7px] text-titanium-grey">G</div>
        </div>
    );
};

/**
 * Telemetry Overlay
 */
const TelemetryOverlay: React.FC<{ speed: number; throttle: number; brake: number }> = ({ speed, throttle, brake }) => (
    <div className="absolute bottom-3 left-3 flex flex-col gap-1.5">
        <div className="flex items-baseline gap-1">
            <motion.span
                className="text-3xl font-black font-rajdhani tabular-nums text-titanium-white"
                style={{ textShadow: '0 0 12px rgba(255,255,255,0.2)' }}
            >
                {Math.round(speed)}
            </motion.span>
            <span className="text-xs text-titanium-grey">km/h</span>
        </div>
        <div className="flex gap-2">
            <div className="w-16">
                <div className="text-[7px] text-titanium-grey mb-0.5">THR</div>
                <div className="h-1 bg-black/60 rounded-full overflow-hidden">
                    <motion.div
                        className="h-full rounded-full"
                        style={{ backgroundColor: COLORS.thermalGreen }}
                        animate={{ width: `${throttle * 100}%` }}
                    />
                </div>
            </div>
            <div className="w-16">
                <div className="text-[7px] text-titanium-grey mb-0.5">BRK</div>
                <div className="h-1 bg-black/60 rounded-full overflow-hidden">
                    <motion.div
                        className="h-full rounded-full"
                        style={{ backgroundColor: COLORS.crimsonLaser }}
                        animate={{ width: `${brake * 100}%` }}
                    />
                </div>
            </div>
        </div>
    </div>
);

const NeuralCore: React.FC<NeuralCoreProps> = ({
    speed, throttle, brake, steering, drs, gForce, tireTemps, brakeZone = false,
}) => {
    // Wheel positions based on actual wheelbase (3.6m) and track width (front 1.6m, rear 1.5m)
    const wheelbase = 3.6 * SCALE;
    const frontTrack = 1.6 * SCALE / 2;
    const rearTrack = 1.5 * SCALE / 2;
    const wheelY = 0.457 * SCALE / 2; // Wheel radius

    const wheelPositions = {
        fl: [-frontTrack, wheelY, wheelbase * 0.4] as [number, number, number],
        fr: [frontTrack, wheelY, wheelbase * 0.4] as [number, number, number],
        rl: [-rearTrack, wheelY, -wheelbase * 0.35] as [number, number, number],
        rr: [rearTrack, wheelY, -wheelbase * 0.35] as [number, number, number],
    };

    return (
        <motion.div
            className="relative w-full h-full rounded-xl overflow-hidden"
            style={{
                background: 'radial-gradient(ellipse at center, rgba(15,25,45,0.95) 0%, rgba(5,5,10,0.98) 100%)',
                border: '1px solid rgba(0,240,255,0.1)',
            }}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.4 }}
        >
            {/* Header */}
            <div className="absolute top-2 left-3 z-10 flex items-center gap-1.5">
                <motion.div
                    className="w-1.5 h-1.5 rounded-full"
                    style={{ backgroundColor: COLORS.synapseCyan }}
                    animate={{ opacity: [0.4, 1, 0.4] }}
                    transition={{ duration: 2, repeat: Infinity }}
                />
                <span className="text-[9px] font-semibold tracking-[0.2em]" style={{ color: COLORS.synapseCyan }}>
                    NEURAL CORE
                </span>
            </div>

            {/* 3D Canvas */}
            <Canvas>
                <PerspectiveCamera makeDefault position={[0.7, 0.4, 0.7]} fov={40} />
                <OrbitControls
                    enableZoom={false}
                    enablePan={false}
                    minPolarAngle={Math.PI / 4}
                    maxPolarAngle={Math.PI / 2.1}
                    autoRotate
                    autoRotateSpeed={0.4}
                />

                {/* Enhanced Lighting for visibility */}
                <ambientLight intensity={0.5} />
                <directionalLight position={[5, 8, 5]} intensity={0.8} color="#ffffff" />
                <directionalLight position={[-3, 5, -3]} intensity={0.4} color="#a0c0ff" />
                <pointLight position={[0, 1.5, 0]} color={COLORS.synapseCyan} intensity={0.4} />
                <pointLight position={[0, 0.3, 0.3]} color="#ffffff" intensity={0.3} />

                {/* Ground grid */}
                <gridHelper
                    args={[3, 30, '#00f0ff', '#00f0ff']}
                    position={[0, -0.005, 0]}
                    material-opacity={0.06}
                    material-transparent={true}
                />

                <Suspense fallback={null}>
                    <F1CarBody drs={drs} />
                    <F1Wheel position={wheelPositions.fl} temp={tireTemps.fl} speed={speed} />
                    <F1Wheel position={wheelPositions.fr} temp={tireTemps.fr} speed={speed} />
                    <F1Wheel position={wheelPositions.rl} temp={tireTemps.rl} isRear speed={speed} />
                    <F1Wheel position={wheelPositions.rr} temp={tireTemps.rr} isRear speed={speed} />
                    <LidarRays brakeZone={brakeZone} />
                </Suspense>
            </Canvas>

            <GForceReticle gForce={gForce} />
            <TelemetryOverlay speed={speed} throttle={throttle} brake={brake} />

            <div className="absolute inset-0 pointer-events-none rounded-xl"
                style={{ boxShadow: 'inset 0 0 30px rgba(0,240,255,0.06)' }}
            />
        </motion.div>
    );
};

export default NeuralCore;
