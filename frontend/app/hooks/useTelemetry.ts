import { useState, useEffect, useRef } from 'react';

export interface TelemetryData {
    timestamp: number;
    speed: number;
    rpm: number;
    gear: number;
    throttle: number;
    brake: number;
    lap: number;
    lap_time: number;
    position: number;
    distance: number;
    drs: boolean;
    ers: number;
    tires: {
        fl: number;
        fr: number;
        rl: number;
        rr: number;
    };
    ai_perception?: {
        lookahead_rays: Array<{
            distance: number;
            curvature: number;
            color: string;
        }>;
        current_reward: number;
        model_stage: number | null;
        track_curvature: number;
        optimal_line?: Array<{
            s: number;
            x: number;
            y: number;
            velocity: number;
            braking_zone: boolean;
        }>;
        overtake_zones?: any; // Placeholder for now
    };
}

export function useTelemetry() {
    const [telemetry, setTelemetry] = useState<TelemetryData>({
        timestamp: 0,
        speed: 0,
        rpm: 0,
        gear: 0,
        throttle: 0,
        brake: 0,
        lap: 1,
        lap_time: 0,
        position: 1,
        distance: 0,
        drs: false,
        ers: 100,
        tires: {
            fl: 85,
            fr: 85,
            rl: 85,
            rr: 85
        }
    });

    const [isConnected, setIsConnected] = useState(false);
    const wsRef = useRef<WebSocket | null>(null);
    const lastUpdateRef = useRef<number>(0);
    const pendingDataRef = useRef<TelemetryData | null>(null);

    useEffect(() => {
        // Connect to WebSocket
        const ws = new WebSocket('ws://localhost:8000/ws');
        wsRef.current = ws;

        ws.onopen = () => {
            console.log('Connected to Telemetry Stream');
            setIsConnected(true);
        };

        ws.onmessage = (event) => {
            try {
                const message = JSON.parse(event.data);
                if (message.type === 'telemetry') {
                    // Store pending data instead of immediately updating
                    pendingDataRef.current = message.data;
                }
            } catch (e) {
                console.error('Failed to parse telemetry:', e);
            }
        };

        ws.onclose = () => {
            console.log('Disconnected from Telemetry Stream');
            setIsConnected(false);
        };

        // Throttled update interval - 500ms for smooth, readable updates
        const updateInterval = setInterval(() => {
            if (pendingDataRef.current) {
                setTelemetry(pendingDataRef.current);
                pendingDataRef.current = null;
            }
        }, 500);

        return () => {
            ws.close();
            clearInterval(updateInterval);
        };
    }, []);

    return { telemetry, isConnected };
}
