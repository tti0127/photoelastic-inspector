"""
광탄성 체결 상태 점검 장치 — 메인 실행 파일
하드웨어: Raspberry Pi + NoIR Camera (OV5647) + LED Ring (70mm)
"""
import signal
import sys
import time

from src.hardware.led import LEDRing
from src.hardware.camera import Camera
from src.processing.detector import WasherDetector
from src.processing.corrector import EnvironmentCorrector
from src.model.inference import Inspector
from src.display.output import print_result

WEIGHTS_PATH = "weights/washer_model.pth"
LED_WARMUP_SEC = 0.3   # LED 안정화 대기


def main() -> None:
    led = LEDRing(pin=18)
    camera = Camera(resolution=(1920, 1080))
    detector = WasherDetector()
    corrector = EnvironmentCorrector()
    inspector = Inspector(WEIGHTS_PATH)

    def _cleanup(sig=None, frame=None):
        print("\n종료 중...")
        led.cleanup()
        camera.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    print("광탄성 체결 상태 점검 장치 준비 완료")
    print("Enter 또는 버튼을 눌러 점검 시작 (Ctrl+C 종료)\n")

    while True:
        input(">> 점검 시작: ")

        print("LED ON — 촬영 중...", end=" ", flush=True)
        led.on()
        time.sleep(LED_WARMUP_SEC)
        image = camera.capture()
        led.off()
        print("완료")

        if image is None:
            print("[오류] 카메라 촬영 실패\n")
            continue

        m_region, r_region, circle = detector.detect(image)

        if m_region is None:
            print("[오류] 와셔를 감지하지 못했습니다. 카메라 위치를 확인하세요.\n")
            continue

        m_corrected = corrector.correct(m_region, r_region)
        result = inspector.predict(m_corrected, r_region)
        print_result(result)


if __name__ == "__main__":
    main()
