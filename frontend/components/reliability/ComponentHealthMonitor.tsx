"use client";

import React, { useEffect, useState, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import styles from './ComponentHealthMonitor.module.css';

interface ComponentHealth {
    mgu_k: number;
    battery: number;
    aero: number;
    ice: number;
}

interface HealthHistory {
    timestamp: number;
    value: number;
}

interface ComponentHealthMonitorProps {
    updater?: number;
}

const ComponentHealthMonitor: React.FC<ComponentHealthMonitorProps> = ({
    updateInterval = 500
}) => {
    const [health, setHealth] = useState<ComponentHealth>({
        mgu_k: 100,
        battery: 100,
        aero: 100,
        ice: 100,
    });

    const [history, setHistory] = useState<Record<string, HealthHistory[]>>({
        mgu_k: [],
        battery: [],
        aero: [],
        ice: []
    });

    const [isLoading, setIsLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const retryCount = useRef(0);

    useEffect(() => {
        const fetchHealth = async () => {
            try {
                const response = await fetch('http://localhost:8000/api/telemetry/component-health');

                if (response.ok) {
                    const data = await response.json();
                    const newHealth = {
                        mgu_k: data.mgu_k || 100,
                        battery: data.battery || 100,
                        aero: data.aero || 100,
                        ice: data.ice || 100,
                    };
                    setHealth(newHealth);

                    // Update history (keep last 20 data points)
                    const timestamp = Date.now();
                    setHistory(prev => {
                        const updated = { ...prev };
                        Object.keys(newHealth).forEach(key => {
                            const compKey = key as keyof ComponentHealth;
                            updated[compKey] = [
                                ...prev[compKey].slice(-19),
                                { timestamp, value: newHealth[compKey] }
                            ];
                        });
                        return updated;
                    });

                    setIsLoading(false);
                    setError(null);
                    retryCount.current = 0;
                } else {
                    throw new Error(`HTTP ${response.status}`);
                }
            } catch (error) {
                console.error('Failed to fetch component health:', error);
                retryCount.current++;

                if (retryCount.current > 5) {
                    setError('Unable to connect to telemetry server');
                    setIsLoading(false);
                }
            }
        };

        fetchHealth();
        const interval = setInterval(fetchHealth, updateInterval);
        return () => clearInterval(interval);
    }, [updateInterval]);

    const getStatusInfo = (value: number): { status: string; color: string; label: string; icon: string } => {
        if (value >= 90) return { status: 'optimal', color: '#00ff87', label: 'Optimal', icon: '✓' };
        if (value >= 70) return { status: 'healthy', color: '#60efff', label: 'Healthy', icon: '•' };
        if (value >= 50) return { status: 'degrading', color: '#ffd700', label: 'Degrading', icon: '▼' };
        if (value >= 30) return { status: 'warning', color: '#ff6b35', label: 'Warning', icon: '!' };
        return { status: 'critical', color: '#ff006e', label: 'CRITICAL', icon: '⚠' };
    };

    const components = [
        { key: 'mgu_k', name: 'MGU-K', icon: '⚡', subtitle: 'Motor Generator' },
        { key: 'battery', name: 'BATTERY', icon: '🔋', subtitle: 'Energy Store' },
        { key: 'aero', name: 'AERO', icon: '✈️', subtitle: 'Active Systems' },
        { key: 'ice', name: 'ICE', icon: '🔥', subtitle: 'Combustion Engine' },
    ];

    const avgHealth = Object.values(health).reduce((sum, v) => sum + v, 0) / 4;
    const hasCritical = Object.values(health).some(v => v < 30);

    if (error) {
        return (
            <div className={styles.monitorContainer}>
                <div className={styles.errorState}>
                    <div className={styles.errorIcon}>⚠️</div>
                    <h3>Telemetry Connection Lost</h3>
                    <p>{error}</p>
                    <button onClick={() => window.location.reload()} className={styles.retryButton}>
                        Retry Connection
                    </button>
                </div>
            </div>
        );
    }

    if (isLoading) {
        return (
            <div className={styles.monitorContainer}>
                <div className={styles.loadingState}>
                    <div className={styles.loadingSpinner}></div>
                    <p>Establishing telemetry link...</p>
                    <div className={styles.loadingDots}>
                        <span>●</span><span>●</span><span>●</span>
                    </div>
                </div>
            </div>
        );
    }

    return (
        <div className={styles.monitorContainer}>
            {/* Header */}
            <div className={styles.header}>
                <div className={styles.headerLeft}>
                    <h2 className={styles.title}>
                        <span className={styles.titleIcon}>⚙️</span>
                        COMPONENT HEALTH
                    </h2>
                    <div className={styles.subtitle}>Real-Time Degradation Monitor</div>
                </div>
                <div className={styles.headerRight}>
                    <div className={`${styles.avgHealthBadge} ${styles[`status-${getStatusInfo(avgHealth).status}`]}`}>
                        <span className={styles.badgeLabel}>AVG</span>
                        <span className={styles.badgeValue}>{avgHealth.toFixed(0)}%</span>
                    </div>
                    <div className={styles.liveIndicator}>
                        <div className={styles.liveDot}></div>
                        <span>LIVE</span>
                    </div>
                </div>
            </div>

            {/* Component Grid */}
            <div className={styles.componentGrid}>
                {components.map(({ key, name, icon, subtitle }) => {
                    const value = health[key as keyof ComponentHealth];
                    const statusInfo = getStatusInfo(value);
                    const trend = history[key].length > 1
                        ? history[key][history[key].length - 1].value - history[key][0].value
                        : 0;

                    return (
                        <motion.div
                            key={key}
                            className={`${styles.componentCard} ${styles[`card-${statusInfo.status}`]}`}
                            initial={{ opacity: 0, y: 20 }}
                            animate={{ opacity: 1, y: 0 }}
                            transition={{ duration: 0.3 }}
                        >
                            {/* Card Header */}
                            <div className={styles.cardHeader}>
                                <div className={styles.cardIcon}>{icon}</div>
                                <div className={styles.cardInfo}>
                                    <div className={styles.cardName}>{name}</div>
                                    <div className={styles.cardSubtitle}>{subtitle}</div>
                                </div>
                                <div className={styles.cardStatus} style={{ color: statusInfo.color }}>
                                    {statusInfo.icon}
                                </div>
                            </div>

                            {/* Health Value */}
                            <div className={styles.healthValue}>
                                <span className={styles.valueNumber} style={{ color: statusInfo.color }}>
                                    {value.toFixed(1)}
                                </span>
                                <span className={styles.valueUnit}>%</span>
                            </div>

                            {/* Progress Bar */}
                            <div className={styles.progressTrack}>
                                <motion.div
                                    className={styles.progressBar}
                                    style={{ backgroundColor: statusInfo.color }}
                                    initial={{ width: 0 }}
                                    animate={{ width: `${value}%` }}
                                    transition={{ duration: 0.6, ease: "easeOut" }}
                                />
                                {/* Grid lines */}
                                <div className={styles.gridLines}>
                                    {[25, 50, 75].map(tick => (
                                        <div key={tick} className={styles.gridLine} style={{ left: `${tick}%` }} />
                                    ))}
                                </div>
                            </div>

                            {/* Status Label & Trend */}
                            <div className={styles.cardFooter}>
                                <span className={styles.statusLabel}>{statusInfo.label}</span>
                                <span className={`${styles.trend} ${trend < 0 ? styles.trendNegative : ''}`}>
                                    {trend < 0 ? '▼' : trend > 0 ? '▲' : '—'} {Math.abs(trend).toFixed(1)}%
                                </span>
                            </div>

                            {/* Mini sparkline */}
                            {history[key].length > 1 && (
                                <svg className={styles.sparkline} viewBox="0 0 100 20">
                                    <polyline
                                        points={history[key].map((h, i) =>
                                            `${(i / (history[key].length - 1)) * 100},${20 - (h.value / 100) * 20}`
                                        ).join(' ')}
                                        style={{ stroke: statusInfo.color }}
                                    />
                                </svg>
                            )}
                        </motion.div>
                    );
                })}
            </div>

            {/* Critical Alert */}
            <AnimatePresence>
                {hasCritical && (
                    <motion.div
                        className={styles.criticalAlert}
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: 'auto' }}
                        exit={{ opacity: 0, height: 0 }}
                    >
                        <div className={styles.alertIcon}>⚠️</div>
                        <div className={styles.alertContent}>
                            <div className={styles.alertTitle}>CRITICAL COMPONENT DETECTED</div>
                            <div className={styles.alertMessage}>
                                Component health below 30%. Reduce power deployment and consider pit stop strategy.
                            </div>
                        </div>
                    </motion.div>
                )}
            </AnimatePresence>
        </div>
    );
};

export default ComponentHealthMonitor;
