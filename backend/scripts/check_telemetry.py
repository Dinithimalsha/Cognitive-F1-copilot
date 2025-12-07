import asyncio
import websockets
import json

async def check_telemetry():
    uri = "ws://localhost:8000/ws"
    async with websockets.connect(uri) as websocket:
        print("Connected to WebSocket")
        
        # Send reset command
        await websocket.send("reset")
        print("Sent reset command")
        
        # Listen for messages
        for _ in range(10):
            message = await websocket.recv()
            data = json.loads(message)
            if data.get("type") == "telemetry":
                telemetry = data["data"]
                speed = telemetry.get("speed", 0)
                print(f"Telemetry: Speed={speed:.1f} km/h, Lap={telemetry.get('lap')}")
                if speed > 0:
                    print("SUCCESS: Speed > 0")
                    return
            else:
                print(f"Received: {data.get('type')}")
                
        print("FAILURE: Speed never went above 0")

if __name__ == "__main__":
    asyncio.run(check_telemetry())
