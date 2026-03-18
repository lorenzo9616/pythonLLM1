"""
Generate a simple 5-page test PDF: "Smartphone Guide for Seniors"
Uses only the Python standard library + reportlab (lightweight PDF generator).
"""
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.units import inch
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "smartphone_guide_for_seniors.pdf")

styles = getSampleStyleSheet()
title_style = ParagraphStyle("Title2", parent=styles["Title"], fontSize=22, spaceAfter=20)
heading_style = ParagraphStyle("Heading", parent=styles["Heading1"], fontSize=16, spaceAfter=12)
body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=12, leading=18, spaceAfter=10)

pages_content = [
    {
        "title": "Getting Started with Your Smartphone",
        "sections": [
            ("What is a Smartphone?",
             "A smartphone is a small computer that fits in your pocket. It can make phone calls, "
             "send messages, take photos, and connect to the internet. Think of it as a phone, camera, "
             "and computer all in one device. Most smartphones today have a touchscreen, which means "
             "you tap, swipe, and pinch the screen with your fingers instead of pressing buttons."),
            ("Turning Your Phone On and Off",
             "To turn your phone on, press and hold the power button (usually on the right side) for "
             "about 3 seconds. You will see the screen light up. To turn it off, press and hold the "
             "same button, then tap 'Power Off' on the screen. If your phone seems frozen, hold the "
             "power button for 10 seconds to force a restart."),
            ("Charging Your Phone",
             "Your phone comes with a charging cable and adapter. Plug the small end into the bottom "
             "of your phone and the larger end into a wall outlet. A lightning bolt or battery icon "
             "will appear on screen when it is charging. Try to charge your phone when it reaches "
             "about 20 percent battery. A full charge usually takes 1 to 2 hours."),
        ],
    },
    {
        "title": "Making Calls and Sending Messages",
        "sections": [
            ("Making a Phone Call",
             "Tap the Phone icon (it looks like an old-fashioned telephone handset). You can type a "
             "phone number using the on-screen keypad, or tap 'Contacts' to find someone you have "
             "saved. Tap the green phone button to start the call. To end the call, tap the red "
             "button on screen."),
            ("Sending a Text Message",
             "Tap the Messages icon (it usually looks like a speech bubble). Tap the 'New Message' "
             "button (often a pencil or plus sign). Type the person's name or phone number at the "
             "top. Type your message in the box at the bottom and tap the Send arrow. Your message "
             "will appear in a colored bubble."),
            ("Video Calls",
             "Video calls let you see the other person while you talk. Popular apps for this include "
             "FaceTime (on iPhones) and Google Meet or WhatsApp (on any smartphone). Open the app, "
             "select a contact, and tap the video camera icon. Make sure you are in a well-lit room "
             "so the other person can see you clearly."),
        ],
    },
    {
        "title": "Using the Internet and Apps",
        "sections": [
            ("Connecting to Wi-Fi",
             "Wi-Fi lets your phone connect to the internet without using mobile data. Go to "
             "Settings, tap Wi-Fi, and turn it on. You will see a list of available networks. Tap "
             "your home network name and enter the password. Once connected, you will see a small "
             "fan-shaped icon at the top of your screen. Wi-Fi is faster and does not count toward "
             "your phone plan's data limit."),
            ("Downloading Apps",
             "Apps are programs that add features to your phone. To get new apps, open the App Store "
             "(iPhone) or Google Play Store (Android). Use the search bar to type what you are "
             "looking for, such as 'weather' or 'news'. Tap the app you want, then tap 'Install' or "
             "'Get'. The app will appear on your home screen when ready."),
            ("Browsing the Internet",
             "Tap the Safari (iPhone) or Chrome (Android) icon to open the web browser. Tap the "
             "address bar at the top and type a website address or a search term. Press Enter or the "
             "search button. You can pinch the screen with two fingers to zoom in on small text. "
             "To go back to a previous page, tap the left arrow at the bottom of the screen."),
        ],
    },
    {
        "title": "Taking Photos and Staying Safe",
        "sections": [
            ("Taking Photos",
             "Open the Camera app by tapping its icon. Point your phone at what you want to "
             "photograph. Hold the phone steady with both hands. Tap the large round button at the "
             "bottom of the screen to take a picture. Your photo is automatically saved to the "
             "Photos or Gallery app. To view your photos later, open the Photos app."),
            ("Keeping Your Phone Safe",
             "Always set a lock screen. Go to Settings and look for 'Screen Lock' or 'Face ID & "
             "Passcode'. Choose a PIN number that is easy for you to remember but hard for others "
             "to guess. Never share your PIN with strangers. Be cautious of unexpected messages or "
             "emails asking for personal information — this is often a scam called phishing."),
            ("Updating Your Phone",
             "Phone updates fix problems and keep your phone safe. When you see a notification about "
             "an update, tap it and follow the instructions. Updates may take 10 to 30 minutes and "
             "your phone will restart. Make sure your phone is charged to at least 50 percent or "
             "plugged in before starting an update."),
        ],
    },
    {
        "title": "Helpful Tips and Troubleshooting",
        "sections": [
            ("Making Text Bigger",
             "If the text on your phone is too small, go to Settings, then Display or Accessibility, "
             "then Text Size or Font Size. Drag the slider to the right to make text larger. You can "
             "also turn on Bold Text to make words easier to read. These changes apply across most "
             "apps on your phone."),
            ("Saving Battery Life",
             "To make your battery last longer: lower the screen brightness (go to Settings then "
             "Display), turn off Wi-Fi and Bluetooth when not in use, and close apps you are not "
             "using. Most phones also have a 'Battery Saver' or 'Low Power Mode' in Settings that "
             "automatically reduces power usage when your battery is low."),
            ("What to Do If Something Goes Wrong",
             "If an app stops working, close it completely and reopen it. If your phone is running "
             "slowly, restart it by turning it off and back on. If you cannot figure out a problem, "
             "write down what happened and ask a family member or visit your phone carrier's store "
             "for help. Remember, you cannot break your phone by tapping the wrong thing — most "
             "actions can be undone."),
        ],
    },
]


def build_pdf():
    doc = SimpleDocTemplate(OUTPUT_PATH, pagesize=letter,
                            topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    story = []

    for i, page in enumerate(pages_content):
        story.append(Paragraph(f"Chapter {i + 1}: {page['title']}", title_style))
        story.append(Spacer(1, 0.2 * inch))
        for heading, body in page["sections"]:
            story.append(Paragraph(heading, heading_style))
            story.append(Paragraph(body, body_style))
            story.append(Spacer(1, 0.1 * inch))
        if i < len(pages_content) - 1:
            story.append(PageBreak())

    doc.build(story)
    print(f"PDF created: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_pdf()
