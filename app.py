# Import all required libraries
from flask import Flask, request, redirect, url_for, render_template, jsonify, flash
import os  # For file system operations
import cv2  # OpenCV for image processing
import numpy as np  # For numerical operations
import base64  # For encoding/decoding images
import face_recognition  # Main face recognition library
import shutil  # For file operations
import time  # For timing functions
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    login_required,
    logout_user,
)  # For user authentication

from sklearn.metrics.pairwise import cosine_similarity  # For face comparison
from sklearn.preprocessing import normalize  # For normalizing face encodings

# Initialize Flask application
app = Flask(__name__)
# Configure upload folder for temporary image storage
app.config["UPLOAD_FOLDER"] = "static/uploads"
# Secret key for session security (in production, use a proper secret key)
app.secret_key = "supersecretkey"

# Initialize Flask-Login for authentication
login_manager = LoginManager()
login_manager.init_app(app)  # Connect to our Flask app
login_manager.login_view = "login"  # Set default login page

# Configure dataset paths
BLACKLISTED_FOLDER = "dataset/Blacklisted"  # Folder for blacklisted faces
ALLOWED_FOLDER = "dataset/Allowed"  # Folder for allowed faces
# Similarity threshold for face matching
COSINE_THRESHOLD = 0.94

# Load OpenCV's Haar cascade classifier as fallback face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


# User class for authentication (inherits from Flask-Login's UserMixin)
class User(UserMixin):
    def __init__(self, id):
        self.id = id  # Simple user identification


# Mock user database (in production, use a real database)
users = {"Ishwar": {"password": "pps@123"}}  # username: password


# Flask-Login user loader callback - required by Flask-Login
@login_manager.user_loader
def load_user(user_id):
    """Load user object from user ID"""
    if user_id in users:  # Check if user exists
        return User(user_id)  # Return User object if exists
    return None  # Return None if user doesn't exist


def load_face_encodings(folder):
    """
    Load and cache face encodings from a folder of images
    Returns tuple: (list of encodings, list of corresponding filenames)
    """
    encodings = []  # Store face encodings
    filenames = []  # Store corresponding filenames
    files = os.listdir(folder)  # Get all files in folder
    print(f"🧠 Loading {len(files)} faces from {folder}...")

    for i, filename in enumerate(files):
        filepath = os.path.join(folder, filename)
        try:
            # Load image using face_recognition library
            image = face_recognition.load_image_file(filepath)
            # Resize for consistent processing
            image = cv2.resize(image, (256, 256))

            # First try HOG (Histogram of Oriented Gradients) face detection
            face_locations = face_recognition.face_locations(image)

            if len(face_locations) == 0:  # If HOG fails
                print(f"⚠️ HOG failed for {filename}. Trying Haar cascade...")
                # Convert to grayscale for Haar cascade
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                # Detect faces using Haar cascade
                faces = face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.1,  # How much to scale image at each pass
                    minNeighbors=5,  # How many neighbors each candidate rectangle should have
                )

                if len(faces) == 0:  # If no faces detected
                    print(f"❌ No face detected in {filename}. Skipping.")
                    continue  # Skip to next image

                # Take largest face if multiple detected
                faces = [max(faces, key=lambda box: box[2] * box[3])]
                # Convert Haar format to face_recognition format (top, right, bottom, left)
                face_locations = [(y, x + w, y + h, x) for (x, y, w, h) in faces]

            # Generate face encodings (128-dimensional feature vector)
            encoding = face_recognition.face_encodings(image, face_locations)
            if encoding:  # If encoding successful
                # Normalize the encoding for better comparison
                normalized = normalize([encoding[0]])[0]
                encodings.append(normalized)
                filenames.append(filename)  # Store corresponding filename
                print(f"✅ Processed {i+1}/{len(files)}: {filename}")
            else:
                print(f"❌ Could not extract encoding from {filename}")
        except Exception as e:
            print(f"⚠️ Error processing {filename}: {str(e)}")

    return encodings, filenames  # Return both encodings and filenames


# Load blacklisted face encodings at startup
blacklisted_encodings, blacklisted_filenames = load_face_encodings(BLACKLISTED_FOLDER)


def find_matching_image(test_image_path):
    """
    Find which specific blacklisted image matches the test image
    Returns filename of matching image or None if no match found
    """
    try:
        # Load test image
        test_image = face_recognition.load_image_file(test_image_path)
        # Get face encodings for test image
        test_encoding = face_recognition.face_encodings(test_image)

        if not test_encoding:  # If no face found
            print("❌ No face found in test image")
            return None

        # Normalize the test encoding
        test_encoding = normalize([test_encoding[0]])[0]

        # Compare with all blacklisted faces
        for idx, bl_enc in enumerate(blacklisted_encodings):
            # Calculate cosine similarity (1=identical, 0=completely different)
            similarity = cosine_similarity([test_encoding], [bl_enc])[0][0]
            if similarity >= COSINE_THRESHOLD:  # If above threshold
                print(
                    f"🔍 Match found with {blacklisted_filenames[idx]} (similarity: {similarity:.2f})"
                )
                return blacklisted_filenames[idx]  # Return matching filename

        print("✅ No matching blacklisted face found")
        return None
    except Exception as e:
        print(f"⚠️ Error in matching: {str(e)}")
        return None


def is_blacklisted(image_path):
    """
    Check if image contains a blacklisted face
    Returns: "blacklisted", "allowed", or "no_face"
    """
    start = time.time()
    print(f"\n🔍 Checking image: {os.path.basename(image_path)}")

    try:
        # Load and preprocess image
        image = face_recognition.load_image_file(image_path)
        image = cv2.resize(image, (256, 256))

        # First try HOG face detection
        face_locations = face_recognition.face_locations(image)

        if len(face_locations) == 0:  # If HOG fails
            print("❌ No face detected using HOG. Trying Haar...")
            # Convert to grayscale for Haar cascade
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            # Detect faces using Haar cascade
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
            if len(faces) == 0:  # If no faces detected
                print("❌ No face detected")
                return "no_face"
            # Take largest face
            faces = [max(faces, key=lambda box: box[2] * box[3])]
            # Convert to face_recognition format
            face_locations = [(y, x + w, y + h, x) for (x, y, w, h) in faces]

        # Get face encodings for detected faces
        unknown_encodings = face_recognition.face_encodings(image, face_locations)

        if not unknown_encodings:  # If no encodings generated
            print("❌ Face encodings could not be computed")
            return "no_face"

        # Compare with blacklisted faces
        for unknown_encoding in unknown_encodings:
            unknown_encoding = normalize([unknown_encoding])[0]
            for bl_enc in blacklisted_encodings:
                similarity = cosine_similarity([unknown_encoding], [bl_enc])[0][0]
                if similarity >= COSINE_THRESHOLD:  # If match found
                    print(f"✅ Blacklisted match found (similarity: {similarity:.2f})")
                    return "blacklisted"

        print("✅ No blacklisted match - Allowed")
        return "allowed"
    except Exception as e:
        print(f"⚠️ Error in is_blacklisted: {str(e)}")
        return "error"
    finally:
        print(f"⏱️ Processing time: {time.time() - start:.2f}s")


def save_allowed_image(image_path):
    """Move an image to the Allowed folder"""
    filename = os.path.basename(image_path)
    allowed_path = os.path.join(ALLOWED_FOLDER, filename)
    # Create Allowed folder if it doesn't exist
    os.makedirs(ALLOWED_FOLDER, exist_ok=True)
    # Move the file
    shutil.move(image_path, allowed_path)
    return allowed_path


def process_image(file):
    """Save uploaded file to upload folder"""
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)  # Save the file
    return filepath


# Authentication Routes
@app.route("/login", methods=["GET", "POST"])
def login():
    """Handle user login"""
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        # Check credentials
        if username in users and users[username]["password"] == password:
            user = User(username)
            login_user(user)  # Create user session
            flash("Logged in successfully!", "success")
            return redirect(url_for("home"))  # Redirect to home page
        else:
            flash("Invalid username or password", "danger")

    # Show login page for GET requests
    return render_template("login.html")


@app.route("/logout")
@login_required  # Only logged-in users can access this
def logout():
    """Handle user logout"""
    logout_user()  # Clear user session
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))  # Redirect to login page


# Protected Routes (require login)
@app.route("/")
@login_required
def home():
    """Main dashboard showing allowed/blocked images"""
    # Get lists of images in each folder
    allowed_images = [
        f
        for f in os.listdir(ALLOWED_FOLDER)
        if os.path.isfile(os.path.join(ALLOWED_FOLDER, f))
    ]
    blocked_images = [
        f
        for f in os.listdir(BLACKLISTED_FOLDER)
        if os.path.isfile(os.path.join(BLACKLISTED_FOLDER, f))
    ]

    # Copy images to uploads folder for display
    for image in allowed_images:
        src = os.path.join(ALLOWED_FOLDER, image)
        dst = os.path.join(app.config["UPLOAD_FOLDER"], "allowed_" + image)
        if not os.path.exists(dst):
            shutil.copy(src, dst)

    for image in blocked_images:
        src = os.path.join(BLACKLISTED_FOLDER, image)
        dst = os.path.join(app.config["UPLOAD_FOLDER"], "blocked_" + image)
        if not os.path.exists(dst):
            shutil.copy(src, dst)

    return render_template(
        "home.html", allowed_images=allowed_images, blocked_images=blocked_images
    )


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    """Handle file uploads"""
    if request.method == "POST":
        if "file" not in request.files:
            flash("No file selected", "warning")
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            flash("No file selected", "warning")
            return redirect(request.url)

        if file:
            filepath = process_image(file)
            status = is_blacklisted(filepath)

            if status == "blacklisted":
                # Find which specific image matched
                matched_filename = find_matching_image(filepath)
                if matched_filename:
                    # Copy matched image for display
                    src = os.path.join(BLACKLISTED_FOLDER, matched_filename)
                    dst = os.path.join(
                        app.config["UPLOAD_FOLDER"], "blocked_" + matched_filename
                    )
                    if not os.path.exists(dst):
                        shutil.copy(src, dst)
                    return render_template(
                        "upload_result.html",
                        result="Blacklisted",
                        filename="blocked_" + matched_filename,
                        matched=True,
                    )

                return render_template(
                    "upload_result.html",
                    result="Blacklisted",
                    filename=os.path.basename(filepath),
                    matched=False,
                )

            elif status == "allowed":
                saved_path = save_allowed_image(filepath)
                return render_template(
                    "upload_result.html",
                    result="Allowed",
                    filename="allowed_" + os.path.basename(saved_path),
                )
            else:
                return render_template(
                    "upload_result.html", result="No face detected", filename=None
                )

    return render_template("upload.html")


@app.route("/webcam")
@login_required
def webcam():
    """Serve webcam interface"""
    return render_template("webcam.html")


@app.route("/webcam_capture", methods=["POST"])
@login_required
def webcam_capture():
    """Handle webcam image capture"""
    try:
        # Get image data from webcam (sent as base64)
        image_data = request.form["image"]
        # Split header from image data
        header, encoded = image_data.split(",", 1)
        # Decode base64 image
        nparr = np.frombuffer(base64.b64decode(encoded), np.uint8)
        # Convert to OpenCV format
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Generate unique filename with timestamp
        timestamp = int(time.time() * 1000)
        filename = f"captured_{timestamp}.jpg"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        # Save image
        cv2.imwrite(filepath, img)
        print(f"\n📸 Saved webcam capture as {filename}")

        # Check if blacklisted
        status = is_blacklisted(filepath)

        if status == "blacklisted":
            # Find matching blacklisted image
            matched_filename = find_matching_image(filepath)
            if matched_filename:
                # Copy matched image for display
                src = os.path.join(BLACKLISTED_FOLDER, matched_filename)
                dst = os.path.join(
                    app.config["UPLOAD_FOLDER"], "blocked_" + matched_filename
                )
                if not os.path.exists(dst):
                    shutil.copy(src, dst)
                return jsonify(
                    {
                        "result": "Blacklisted",
                        "filename": "blocked_" + matched_filename,
                        "matched": True,
                    }
                )

            # If no specific match found
            return jsonify(
                {"result": "Blacklisted", "filename": filename, "matched": False}
            )

        elif status == "allowed":
            saved_path = save_allowed_image(filepath)
            return jsonify(
                {
                    "result": "Allowed",
                    "filename": "allowed_" + os.path.basename(saved_path),
                }
            )

        else:  # no_face or error
            return jsonify(
                {
                    "result": (
                        "No face detected"
                        if status == "no_face"
                        else "Processing error"
                    ),
                    "filename": filename,
                }
            )

    except Exception as e:
        print(f"⚠️ Error in webcam_capture: {str(e)}")
        return jsonify({"result": "Server error", "error": str(e)}), 500


# Create required directories if they don't exist
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(BLACKLISTED_FOLDER, exist_ok=True)
os.makedirs(ALLOWED_FOLDER, exist_ok=True)

# Run the application
if __name__ == "__main__":
    app.run(debug=True)
