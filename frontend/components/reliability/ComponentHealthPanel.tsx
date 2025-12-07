"use client";

import React, { useEffect, useState } from 'react';
import styles from './ComponentHealthPanel.module.css';

interface ComponentHealth {
    mgu_k: number;
    battery: number;
    aero: number;
    ice: number;
}

interface ComponentHealthPanelProps {
    updateInterval?: number;
}

const ComponentHealthPanel: React.FC<ComponentHealthPanelProps> = ({
    updateInterval = 1000
}) => {
    const [health, setHealth] = useState<ComponentHealth>({
        mgu_k: 100,
        battery: 100,
        aero: 100,
        ice: 100,
    });

    const [isLoading, setIsLoading] = useState(true);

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
                }
            } catch (error) {
                console.error('Failed to fetch component health:', error);
                // Keep using previous values on error
            }
        };

        fetchHealth();
        const interval = setInterval(fetchHealth, updateInterval);
        return () => clearInterval(interval);
    }, [updateInterval]);

    const getStatus = (value: number): 'healthy' | 'degrading' | 'warning' | 'critical' => {
        if (value >= 80) return 'healthy';
        if (value >= 50) return 'degrading';
        if (value >= 25) return 'warning';
        return 'critical';
    };

    const getStatusLabel = (status: string): string => {
        switch (status) {
            case 'healthy': return '✅ Optimal';
            case 'degrading': return '📉 Degrading';
            case 'warning': return '⚠️  Warning';
            case 'critical': return '🚨 Critical';
            default: return '';
        }
    };

    const renderHealthBar = (
        label: string,
        value: number,
        icon: string,
        component: keyof ComponentHealth
    ) => {
        const status = getStatus(value);

        return (
            <div key={component} className={`${styles.healthBarContainer} ${styles[`status-${status}`]}`}>
                <div className={styles.healthBarHeader}>
                    <span className={styles.healthIcon}>{icon}</span>
                    <span className={styles.healthLabel}>{label}</span>
                    <span className={styles.healthValue}>{value.toFixed(1)}%</span>
                </div>

                <div className={styles.healthBarTrack}>
                    <div
                        className={styles.healthBarFill}
                        style={{ width: `${Math.max(0, Math.min(100, value))}%` }}
                    />
                </div>

                <div className={styles.healthBarStatus}>
                    {getStatusLabel(status)}
                </div>
            </div>
        );
    };

    const hasCriticalComponents = Object.values(health).some(v => v < 30);
    const avgHealth = Object.values(health).reduce((sum, v) => sum + v, 0) / 4;

    return (
        <div className={styles.componentHealthPanel}>
            <div className={styles.panelHeader}>
                <h2 className={styles.panelTitle}>
                    <span className={styles.titleIcon}>🔧</span>
                    Component Health Monitor
                </h2>
                {!isLoading && (
                    <div className={`${styles.avgHealthBadge} ${styles[`status-${getStatus(avgHealth)}`]}`}>
                        Avg: {avgHealth.toFixed(0)}%
                    </div>
                )}
            </div>

            {isLoading ? (
                <div className={styles.loadingState}>
                    <div className={styles.spinner}></div>
                    <p>Initializing component monitoring...</p>
                </div>
            ) : (
                <>
                    <div className={styles.healthGrid}>
                        {renderHealthBar('MGU-K (Motor Generator)', health.mgu_k, '⚡', 'mgu_k')}
                        {renderHealthBar('Energy Store (Battery)', health.battery, '🔋', 'battery')}
                        {renderHealthBar('Active Aerodynamics', health.aero, '✈️', 'aero')}
                        {renderHealthBar('ICE (Engine)', health.ice, '🔥', 'ice')}
                    </div>

                    {hasCriticalComponents && (
                        <div className={styles.failureRiskWarning}>
                            <div className={styles.warningHeader}>
                                <span className={styles.warningIcon}>⚠️</span>
                                <span className={styles.warningTitle}>FAILURE RISK ALERT</span>
                            </div>
                            <p className={styles.warningText}>
                                Component health below critical threshold. Reduce power deployment and consider pit stop.
                            </p>
                        </div>
                    )}
                </>
            )}
        </div>
    );
};

export default ComponentHealthPanel;
