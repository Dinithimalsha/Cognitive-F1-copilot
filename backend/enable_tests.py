"""
Script to enable all collision detection tests by uncommenting assertions.
"""

import re

def enable_tests():
    """Remove pytest.skip and uncomment assertions"""
    filepath = "tests/simulation/multi_agent/test_collision_detection.py"
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Remove pytest.skip lines
    content = re.sub(r'\s+pytest\.skip\("Implementation pending"\)', '', content)
    
    # Uncomment detector/assertion lines
    content = content.replace('        # detector', '        detector')
    content = content.replace('        # collision', '        collision')
    content = content.replace('        # ttc', '        ttc')
    content = content.replace('        # safe_dist', '        safe_dist')
    content = content.replace('        # assert', '        assert')
    content = content.replace('        # Expected', '        # Expected')
    content = content.replace('        # TTC', '        # TTC')
    content = content.replace('        # 2-second', '        # 2-second')
    content = content.replace('        # Minimum',  '        # Minimum')
    content = content.replace('        # Should', '        # Should')
    content = content.replace('        # start', '        start')
    content = content.replace('        # for', '        for')
    content = content.replace('        # elapsed', '        elapsed')
    content = content.replace('        # avg_time', '        avg_time')
    content = content.replace('        # # 100', '        # 100')
    
    with open(filepath, 'w') as f:
        f.write(content)
    
    print("✅ Tests enabled successfully!")

if __name__ == "__main__":
    enable_tests()
