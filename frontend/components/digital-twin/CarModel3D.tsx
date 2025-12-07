"use client";

import { Canvas } from '@react-three/fiber';
import { OrbitControls, PerspectiveCamera } from '@react-three/drei';
import { useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

function F1CarWireframe() {
    const carRef = useRef<THREE.Group>(null);

    // Auto-rotate the car
    useFrame((state) => {
        if (carRef.current) {
            carRef.current.rotation.y += 0.005;
        }
    });

    return (
        <group ref={carRef}>
            {/* Main chassis body (low, wide, aerodynamic) */}
            <mesh position={[0, 0.3, 0]}>
                <boxGeometry args={[1.8, 0.4, 4]} />
                <meshStandardMaterial
                    color="#00F0FF"
                    wireframe
                    emissive="#00F0FF"
                    emissiveIntensity={0.5}
                />
            </mesh>

            {/* Cockpit (raised section) */}
            <mesh position={[0, 0.7, -0.5]}>
                <boxGeometry args={[0.8, 0.4, 1.5]} />
                <meshStandardMaterial
                    color="#00F0FF"
                    wireframe
                    emissive="#00F0FF"
                    emissiveIntensity={0.6}
                />
            </mesh>

            {/* Front wing (wide and low) */}
            <mesh position={[0, 0.1, 2.2]}>
                <boxGeometry args={[2.2, 0.1, 0.3]} />
                <meshStandardMaterial
                    color="#00FF9D"
                    wireframe
                    emissive="#00FF9D"
                    emissiveIntensity={0.5}
                />
            </mesh>

            {/* Rear wing (elevated) */}
            <mesh position={[0, 0.9, -2.2]}>
                <boxGeometry args={[1.8, 0.6, 0.2]} />
                <meshStandardMaterial
                    color="#00FF9D"
                    wireframe
                    emissive="#00FF9D"
                    emissiveIntensity={0.5}
                />
            </mesh>

            {/* Rear wing support pillars */}
            <mesh position={[-0.5, 0.6, -2.2]}>
                <cylinderGeometry args={[0.05, 0.05, 0.6, 8]} />
                <meshStandardMaterial
                    color="#FFD600"
                    wireframe
                    emissive="#FFD600"
                    emissiveIntensity={0.3}
                />
            </mesh>
            <mesh position={[0.5, 0.6, -2.2]}>
                <cylinderGeometry args={[0.05, 0.05, 0.6, 8]} />
                <meshStandardMaterial
                    color="#FFD600"
                    wireframe
                    emissive="#FFD600"
                    emissiveIntensity={0.3}
                />
            </mesh>

            {/* Wheels (4 tires) */}
            {/* Front Left */}
            <mesh position={[-0.9, 0.3, 1.5]} rotation={[0, 0, Math.PI / 2]}>
                <cylinderGeometry args={[0.35, 0.35, 0.3, 16]} />
                <meshStandardMaterial
                    color="#566275"
                    wireframe
                    emissiveemissive="#00F0FF"
                    emissiveIntensity={0.2}
                />
            </mesh>
            {/* Front Right */}
            <mesh position={[0.9, 0.3, 1.5]} rotation={[0, 0, Math.PI / 2]}>
                <cylinderGeometry args={[0.35, 0.35, 0.3, 16]} />
                <meshStandardMaterial
                    color="#566275"
                    wireframe
                    emissive="#00F0FF"
                    emissiveIntensity={0.2}
                />
            </mesh>
            {/* Rear Left */}
            <mesh position={[-0.9, 0.3, -1.2]} rotation={[0, 0, Math.PI / 2]}>
                <cylinderGeometry args={[0.4, 0.4, 0.35, 16]} />
                <meshStandardMaterial
                    color="#566275"
                    wireframe
                    emissive="#FF2A6D"
                    emissiveIntensity={0.3}
                />
            </mesh>
            {/* Rear Right */}
            <mesh position={[0.9, 0.3, -1.2]} rotation={[0, 0, Math.PI / 2]}>
                <cylinderGeometry args={[0.4, 0.4, 0.35, 16]} />
                <meshStandardMaterial
                    color="#566275"
                    wireframe
                    emissive="#FF2A6D"
                    emissiveIntensity={0.3}
                />
            </mesh>

            {/* Halo (safety device) */}
            <mesh position={[0, 0.9, -0.3]}>
                <torusGeometry args={[0.5, 0.05, 8, 16, Math.PI]} />
                <meshStandardMaterial
                    color="#00F0FF"
                    wireframe
                    emissive="#00F0FF"
                    emissiveIntensity={0.7}
                />
            </mesh>

            {/* Engine cover/airbox */}
            <mesh position={[0, 0.8, -1.2]}>
                <boxGeometry args={[0.6, 0.3, 1]} />
                <meshStandardMaterial
                    color="#00F0FF"
                    wireframe
                    emissive="#00F0FF"
                    emissiveIntensity={0.4}
                />
            </mesh>
        </group>
    );
}

export default function CarModel3D() {
    return (
        <div className="w-full h-full relative">
            <Canvas>
                <PerspectiveCamera makeDefault position={[4, 3, 6]} fov={50} />

                {/* Lighting setup for holographic effect */}
                <ambientLight intensity={0.3} />
                <pointLight position={[10, 10, 10]} intensity={1} color="#00F0FF" />
                <pointLight position={[-10, 5, -10]} intensity={0.5} color="#00FF9D" />
                <spotLight
                    position={[0, 10, 0]}
                    angle={0.3}
                    penumbra={1}
                    intensity={0.5}
                    color="#FFD600"
                />

                {/* The F1 Car */}
                <F1CarWireframe />

                {/* Interactive controls */}
                <OrbitControls
                    enableZoom={true}
                    enablePan={false}
                    minDistance={3}
                    maxDistance={12}
                    maxPolarAngle={Math.PI / 2}
                />

                {/* Grid floor for spatial reference */}
                <gridHelper
                    args={[10, 10, '#00F0FF', '#566275']}
                    position={[0, -0.5, 0]}
                />
            </Canvas>

            {/* Overlay labels */}
            <div className="absolute top-4 left-4 glass-panel p-3 chamfer-sm">
                <div className="text-synapse-cyan text-glow-cyan text-xs font-rajdhani">
                    DIGITAL TWIN
                </div>
                <div className="text-titanium-grey text-[10px] mt-1">
                    Drag to rotate • Scroll to zoom
                </div>
            </div>

            {/* System status indicators */}
            <div className="absolute bottom-4 right-4 flex space-x-2">
                <div className="glass-panel px-3 py-1 chamfer-sm">
                    <span className="text-quantum-mint text-glow-mint text-xs">DRS</span>
                </div>
                <div className="glass-panel px-3 py-1 chamfer-sm">
                    <span className="text-solar-amber text-glow-amber text-xs">ERS</span>
                </div>
            </div>
        </div>
    );
}
