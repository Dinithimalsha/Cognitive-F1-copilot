"use client";

import React, { useState, useEffect, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

/**
 * CommandDeck - Zone E: The interaction layer
 * 
 * Features:
 * - Voice Waveform (animated)
 * - Transcript Log (typewriter effect)
 * - Quick Action macros (long-press with ring)
 */

interface CommandDeckProps {
    telemetry: any;
    onCommand?: (command: string) => void;
}

// Color System
const COLORS = {
    synapseCyan: '#00f0ff',
    thermalGreen: '#00ff9d',
    tungstenOrange: '#ff9f1c',
    crimsonLaser: '#ff0055',
    titaniumWhite: '#ffffff',
};

/**
 * VoiceWaveform - Animated audio visualizer
 */
const VoiceWaveform: React.FC<{ isActive: boolean }> = ({ isActive }) => {
    const bars = 24;

    return (
        <div className="flex items-center justify-center gap-[2px] h-12">
            {[...Array(bars)].map((_, i) => (
                <motion.div
                    key={i}
                    className="w-[3px] rounded-full"
                    style={{
                        backgroundColor: isActive ? COLORS.synapseCyan : 'rgba(255,255,255,0.2)',
                    }}
                    animate={isActive ? {
                        height: [4, Math.random() * 30 + 10, 4],
                        opacity: [0.5, 1, 0.5],
                    } : {
                        height: 4,
                        opacity: 0.3,
                    }}
                    transition={{
                        duration: 0.15 + Math.random() * 0.1,
                        repeat: isActive ? Infinity : 0,
                        repeatType: 'reverse',
                        delay: i * 0.02,
                    }}
                />
            ))}
        </div>
    );
};

/**
 * TypewriterText - Character-by-character text animation
 */
const TypewriterText: React.FC<{ text: string; speed?: number }> = ({ text, speed = 20 }) => {
    const [displayedText, setDisplayedText] = useState('');
    const [cursorVisible, setCursorVisible] = useState(true);

    useEffect(() => {
        setDisplayedText('');
        let index = 0;
        const interval = setInterval(() => {
            if (index < text.length) {
                setDisplayedText(text.substring(0, index + 1));
                index++;
            } else {
                clearInterval(interval);
            }
        }, speed);

        return () => clearInterval(interval);
    }, [text, speed]);

    // Cursor blink
    useEffect(() => {
        const cursorInterval = setInterval(() => {
            setCursorVisible(v => !v);
        }, 500);
        return () => clearInterval(cursorInterval);
    }, []);

    return (
        <span className="font-mono text-sm">
            {displayedText}
            <span className={`inline-block w-2 h-4 ml-0.5 ${cursorVisible ? 'bg-synapse-cyan' : 'bg-transparent'}`} />
        </span>
    );
};

/**
 * QuickActionButton - Long-press with filling ring animation
 */
const QuickActionButton: React.FC<{
    label: string;
    icon: string;
    color: string;
    onActivate: () => void;
    holdDuration?: number;
}> = ({ label, icon, color, onActivate, holdDuration = 1000 }) => {
    const [isHolding, setIsHolding] = useState(false);
    const [progress, setProgress] = useState(0);
    const holdTimer = useRef<NodeJS.Timeout | null>(null);
    const progressInterval = useRef<NodeJS.Timeout | null>(null);

    const startHold = () => {
        setIsHolding(true);
        setProgress(0);

        const startTime = Date.now();
        progressInterval.current = setInterval(() => {
            const elapsed = Date.now() - startTime;
            const newProgress = Math.min(100, (elapsed / holdDuration) * 100);
            setProgress(newProgress);
        }, 16);

        holdTimer.current = setTimeout(() => {
            onActivate();
            endHold();
        }, holdDuration);
    };

    const endHold = () => {
        setIsHolding(false);
        setProgress(0);
        if (holdTimer.current) clearTimeout(holdTimer.current);
        if (progressInterval.current) clearInterval(progressInterval.current);
    };

    return (
        <motion.button
            className="relative w-16 h-16 rounded-xl flex flex-col items-center justify-center gap-1"
            style={{
                background: 'rgba(10,10,15,0.8)',
                border: `1px solid ${isHolding ? color : 'rgba(255,255,255,0.1)'}`,
            }}
            onMouseDown={startHold}
            onMouseUp={endHold}
            onMouseLeave={endHold}
            onTouchStart={startHold}
            onTouchEnd={endHold}
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
        >
            {/* Progress Ring */}
            <svg className="absolute inset-0 w-full h-full -rotate-90">
                <circle
                    cx="32" cy="32" r="28"
                    fill="none"
                    stroke="rgba(255,255,255,0.1)"
                    strokeWidth="2"
                />
                <motion.circle
                    cx="32" cy="32" r="28"
                    fill="none"
                    stroke={color}
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeDasharray={2 * Math.PI * 28}
                    style={{
                        strokeDashoffset: 2 * Math.PI * 28 * (1 - progress / 100),
                        filter: `drop-shadow(0 0 4px ${color})`,
                    }}
                />
            </svg>

            {/* Content */}
            <span className="text-lg">{icon}</span>
            <span className="text-[8px] font-medium tracking-wider" style={{ color: isHolding ? color : 'rgba(255,255,255,0.6)' }}>
                {label}
            </span>
        </motion.button>
    );
};

const CommandDeck: React.FC<CommandDeckProps> = ({ telemetry, onCommand }) => {
    const [isListening, setIsListening] = useState(false);
    const [transcript, setTranscript] = useState("");
    const [aiResponse, setAiResponse] = useState("");
    const [isProcessing, setIsProcessing] = useState(false);

    const recognitionRef = useRef<any>(null);

    // Initialize Speech Recognition
    useEffect(() => {
        if (typeof window !== 'undefined' && (window as any).webkitSpeechRecognition) {
            const SpeechRecognition = (window as any).webkitSpeechRecognition;
            recognitionRef.current = new SpeechRecognition();
            recognitionRef.current.continuous = false;
            recognitionRef.current.interimResults = false;
            recognitionRef.current.lang = 'en-US';

            recognitionRef.current.onresult = (event: any) => {
                const text = event.results[0][0].transcript;
                setTranscript(text);
                handleQuery(text);
            };

            recognitionRef.current.onend = () => setIsListening(false);
            recognitionRef.current.onerror = () => setIsListening(false);
        }
    }, []);

    const toggleListening = () => {
        if (isListening) {
            recognitionRef.current?.stop();
        } else {
            setTranscript("");
            setAiResponse("");
            recognitionRef.current?.start();
            setIsListening(true);
        }
    };

    const handleQuery = async (text: string) => {
        setIsProcessing(true);
        try {
            const res = await fetch('http://localhost:8000/api/engineer/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: text })
            });
            const data = await res.json();
            setAiResponse(data.reply || "No response received.");
        } catch (error) {
            setAiResponse("Comms failure. Check connection.");
        } finally {
            setIsProcessing(false);
        }
    };

    const handleQuickAction = (action: string) => {
        setTranscript(action);
        handleQuery(action);
        onCommand?.(action);
    };

    return (
        <motion.div
            className="w-full h-full p-4"
            initial={{ y: 100, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            transition={{ duration: 0.6, delay: 0.4 }}
        >
            <div
                className="h-full rounded-xl p-4 flex items-center gap-6"
                style={{
                    background: 'linear-gradient(180deg, rgba(10,10,15,0.95) 0%, rgba(10,10,15,0.8) 100%)',
                    border: '1px solid rgba(255,255,255,0.05)',
                    backdropFilter: 'blur(20px)',
                }}
            >
                {/* Left: Quick Actions */}
                <div className="flex gap-2">
                    <QuickActionButton
                        label="BOX"
                        icon="🔧"
                        color={COLORS.tungstenOrange}
                        onActivate={() => handleQuickAction("Box this lap")}
                    />
                    <QuickActionButton
                        label="CHARGE"
                        icon="⚡"
                        color={COLORS.thermalGreen}
                        onActivate={() => handleQuickAction("Charge battery")}
                    />
                </div>

                {/* Center: Voice Interface */}
                <div className="flex-1 flex flex-col items-center gap-2">
                    {/* AI Response with Typewriter */}
                    <div className="h-8 flex items-center justify-center">
                        <AnimatePresence mode="wait">
                            {isProcessing ? (
                                <motion.span
                                    className="text-titanium-grey text-sm"
                                    initial={{ opacity: 0 }}
                                    animate={{ opacity: [0.5, 1, 0.5] }}
                                    transition={{ duration: 0.5, repeat: Infinity }}
                                >
                                    PROCESSING...
                                </motion.span>
                            ) : aiResponse ? (
                                <motion.div
                                    className="text-synapse-cyan"
                                    initial={{ opacity: 0 }}
                                    animate={{ opacity: 1 }}
                                >
                                    <TypewriterText text={aiResponse} speed={15} />
                                </motion.div>
                            ) : transcript ? (
                                <motion.span
                                    className="text-titanium-grey text-sm italic"
                                    initial={{ opacity: 0 }}
                                    animate={{ opacity: 1 }}
                                >
                                    "{transcript}"
                                </motion.span>
                            ) : null}
                        </AnimatePresence>
                    </div>

                    {/* Waveform */}
                    <VoiceWaveform isActive={isListening} />

                    {/* Voice Button */}
                    <motion.button
                        className={`w-14 h-14 rounded-full flex items-center justify-center transition-all ${isListening
                                ? 'bg-hyper-red/20 border-2 border-hyper-red'
                                : 'bg-synapse-cyan/10 border-2 border-synapse-cyan/30 hover:border-synapse-cyan'
                            }`}
                        onClick={toggleListening}
                        whileHover={{ scale: 1.05 }}
                        whileTap={{ scale: 0.95 }}
                        animate={isListening ? {
                            boxShadow: ['0 0 0px rgba(255,0,85,0)', '0 0 30px rgba(255,0,85,0.5)', '0 0 0px rgba(255,0,85,0)']
                        } : {}}
                        transition={{ duration: 1, repeat: Infinity }}
                    >
                        <svg
                            className={`w-6 h-6 ${isListening ? 'text-hyper-red' : 'text-synapse-cyan'}`}
                            fill="none"
                            stroke="currentColor"
                            viewBox="0 0 24 24"
                        >
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
                        </svg>
                    </motion.button>

                    <span className="text-[10px] text-titanium-grey tracking-widest">
                        {isListening ? 'LISTENING...' : 'HOLD TO SPEAK'}
                    </span>
                </div>

                {/* Right: Quick Actions */}
                <div className="flex gap-2">
                    <QuickActionButton
                        label="DEPLOY"
                        icon="🚀"
                        color={COLORS.synapseCyan}
                        onActivate={() => handleQuickAction("Deploy ERS")}
                    />
                    <QuickActionButton
                        label="PUSH"
                        icon="🏎️"
                        color={COLORS.crimsonLaser}
                        onActivate={() => handleQuickAction("Push hard this lap")}
                    />
                </div>
            </div>
        </motion.div>
    );
};

export default CommandDeck;
