"use client";

import React, { useEffect, useState, useRef } from 'react';
import { motion } from 'framer-motion';
import styles from './CompactHealthBar.module.css';

interface ComponentHealth {
    mgu_k: number;
    battery: number;
    aero: number;
    ice: number;
}

interface CompactHealthBarProps {
    updateInterval?: number;
}

const CompactHealthBar: React.FC<CompactHealthBarProps> = ({
    updateInterval = 500
}) => {
    const [health, setHealth] = useState<ComponentHealth>({
        mgu_k: 100,
        battery: 100,
        aero: 100,
        ice: 100,
    });

    const [isLoading, setIsLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [hoveredComponent, setHoveredComponent] = useState<string | null>(null);
    const retryCount = useRef(0);

    useEffect(() => {
        const fetchHealth = async () => {
            try {
                const response = await fetch('http://localhost:8000/api/telemetry/component-health');

                if (response.ok) {
                    const data = await response.json();
                    setHealth({
                        mgu_k: data.mgu_k || 100,
                        battery: data.battery || 100,
                        aero: data.aero || 100,
                        ice: data.ice || 100,
                    });

                    setIsLoading(false);
                    setError(null);
                    retryCount.current = 0;
                } else {
                    throw new Error(`HTTP ${response.status}`);
                }
            } catch (error) {
                retryCount.current++;
                if (retryCount.current > 5) {
                    setError('Telemetry Error');
                    setIsLoading(false);
                }
            }
        };

        fetchHealth();
        const interval = setInterval(fetchHealth, updateInterval);
        return () => clearInterval(interval);
    }, [updateInterval]);

    const getStatusColor = (value: number): string => {
        if (value >= 90) return '#00ff87';
        if (value >= 70) return '#60efff';
        if (value >= 50) return '#ffd700';
        if (value >= 30) return '#ff6b35';
        return '#ff006e';
    };

    const getStatusLabel = (value: number): string => {
        if (value >= 90) return 'OPT';
        if (value >= 70) return 'HLTH';
        if (value >= 50) return 'DEG';
        if (value >= 30) return 'WARN';
        return 'CRIT';
    };

    const components = [
        { key: 'mgu_k', name: 'MGU-K', icon: '⚡' },
        { key: 'battery', name: 'BATTERY', icon: '🔋' },
        { key: 'aero', name: 'AERO', icon: '✈️' },
        { key: 'ice', name: 'ICE', icon: '🔥' },
    ];

    const avgHealth = Object.values(health).reduce((a, b) => a + b, 0) / 4;
    const hasCritical = Object.values(health).some(v => v < 30);

    if (error) {
        return (
            <div className={styles.barContainer}>
                <div className={styles.errorBar}>
                    <span className={styles.errorIcon}>⚠️</span>
                    <span className={styles.errorText}>{error}</span>
                </div>
            </div>
        );
    }

    if (isLoading) {
        return (
            <div className={styles.barContainer}>
                <div className={styles.loadingBar}>
                    <div className={styles.loadingDot}></div>
                    <span>Initializing telemetry...</span>
                </div>
            </div>
        );
    }

    return (
        <div className={`${styles.barContainer} ${hasCritical ? styles.critical : ''}`}>
            {/* Left: Title & Average */}
            <div className={styles.barHeader}>
                <span className={styles.title}>⚙️ COMPONENT HEALTH</span>
                <div className={styles.avgBadge} style={{ color: getStatusColor(avgHealth) }}>
                    <span className={styles.avgLabel}>AVG</span>
                    <span className={styles.avgValue}>{avgHealth.toFixed(0)}%</span>
                </div>
                <div className={styles.liveDot}></div>
            </div>

            {/* Right: Compact Component Metrics */}
            <div className={styles.componentsGrid}>
                {components.map(({ key, name, icon }) => {
                    const value = health[key as keyof ComponentHealth];
                    const color = getStatusColor(value);
                    const label = getStatusLabel(value);
                    const isCritical = value < 30;

                    return (
                        <motion.div
                            key={key}
                            className={`${styles.component} ${isCritical ? styles.componentCritical : ''}`}
                            onHoverStart={() => setHoveredComponent(key)}
                            onHoverEnd={() => setHoveredComponent(null)}
                            whileHover={{ scale: 1.02 }}
                        >
                            {/* Icon & Name */}
                            <div className={styles.componentHeader}>
                                <span className={styles.icon}>{icon}</span>
                                <span className={styles.name}>{name}</span>
                            </div>

                            {/* Value & Status */}
                            <div className={styles.valueSection}>
                                <span className={styles.value} style={{ color }}>
                                    {value.toFixed(1)}%
                                </span>
                                <span className={styles.status} style={{ color }}>
                                    {label}
                                </span>
                            </div>

                            {/* Inline Progress Bar */}
                            <div className={styles.progressTrack}>
                                <motion.div
                                    className={styles.progressFill}
                                    style={{
                                        backgroundColor: color,
                                        boxShadow: `0 0 10px ${color}`
                                    }}
                                    initial={{ width: 0 }}
                                    animate={{ width: `${value}%` }}
                                    transition={{ duration: 0.5, ease: 'easeOut' }}
                                />
                                {/* Grid markers */}
                                {[25, 50, 75].map(tick => (
                                    <div key={tick} className={styles.gridMark} style={{ left: `${tick}%` }} />
                                ))}
                            </div>

                            {/* Hover Tooltip */}
                            {hoveredComponent === key && (
                                <motion.div
                                    className={styles.tooltip}
                                    initial={{ opacity: 0, y: -5 }}
                                    animate={{ opacity: 1, y: 0 }}
                                    exit={{ opacity: 0 }}
                                >
                                    <div className={styles.tooltipTitle}>{name}</div>
                                    <div className={styles.tooltipValue}>{value.toFixed(2)}%</div>
                                    <div className={styles.tooltipStatus}>Status: {label}</div>
                                </motion.div>
                            )}
                        </motion.div>
                    );
                })}
            </div>

            {/* Critical Alert Indicator (subtle, inline) */}
            {hasCritical && (
                <div className={styles.criticalIndicator}>
                    <span className={styles.criticalIcon}>⚠</span>
                    <span className={styles.criticalText}>CRITICAL</span>
                </div>
            )}
        </div>
    );
};

export default CompactHealthBar;
