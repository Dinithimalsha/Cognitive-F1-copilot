"""
Test script to verify telemetry data is being generated correctly.
"""
import asyncio
import sys
from src.integration.event_bus import EventBus, EventTopic

async def test_telemetry_stream():
    """Monitor telemetry stream for 10 seconds and print values."""
    bus = EventBus()
    await bus.start()
    
    telemetry_count = 0
    
    async def print_telemetry(event):
        nonlocal telemetry_count
        telemetry_count += 1
        
        data = event.payload
        
        if telemetry_count % 60 == 0:  # Print every 60 frames (1 second)
            print(f"\n=== Telemetry Frame {telemetry_count} ===")
            print(f"Speed: {data.get('speed', 0):.1f} km/h")
            print(f"RPM: {data.get('rpm', 0):.0f}")
            print(f"Gear: {data.get('gear', 0)}")
            print(f"Throttle: {data.get('throttle', 0)*100:.1f}%")
            print(f"Brake: {data.get('brake', 0)*100:.1f}%")
            print(f"DRS: {'OPEN' if data.get('drs', False) else 'CLOSED'}")
            print(f"ERS: {data.get('ers', 0):.1f}%")
    
    # Subscribe to telemetry
    bus.subscribe(EventTopic.TELEMETRY_RAW, print_telemetry)
    
    # Start system runner (which starts SimulationService)
    from src.main import SystemRunner
    runner = SystemRunner()
    await runner.start()
    
    # Monitor for 10 seconds
    await asyncio.sleep(10)
    
    print(f"\n\nTotal telemetry frames received: {telemetry_count}")
    print(f"Expected: ~600 (60 Hz × 10s)")
    
    await runner.stop()
    await bus.stop()

if __name__ == "__main__":
    asyncio.run(test_telemetry_stream())
