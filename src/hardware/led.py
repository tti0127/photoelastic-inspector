import time

try:
    import RPi.GPIO as GPIO
    _RPI = True
except ImportError:
    _RPI = False

LED_PIN = 18  # BCM


class LEDRing:
    def __init__(self, pin: int = LED_PIN):
        self.pin = pin
        if _RPI:
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.pin, GPIO.OUT)
            GPIO.output(self.pin, GPIO.LOW)

    def on(self):
        if _RPI:
            GPIO.output(self.pin, GPIO.HIGH)

    def off(self):
        if _RPI:
            GPIO.output(self.pin, GPIO.LOW)

    def flash(self, duration: float = 0.5):
        self.on()
        time.sleep(duration)
        self.off()

    def cleanup(self):
        self.off()
        if _RPI:
            GPIO.cleanup(self.pin)

    def __enter__(self):
        self.on()
        return self

    def __exit__(self, *_):
        self.off()
