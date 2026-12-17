
document.addEventListener("DOMContentLoaded", function () {

    // Show selected image filename
    const imageInput = document.getElementById("image");

    if (imageInput) {
        imageInput.addEventListener("change", function () {
            const file = this.files[0];

            if (file) {
                const allowedTypes = [
                    "image/jpeg",
                    "image/png",
                    "image/bmp",
                    "image/webp"
                ];

                if (!allowedTypes.includes(file.type)) {
                    alert("Please select a PNG, JPG, BMP, or WEBP image.");
                    this.value = "";
                    return;
                }

                if (file.size > 8 * 1024 * 1024) {
                    alert("Image size must not exceed 8 MB.");
                    this.value = "";
                    return;
                }
            }
        });
    }

    // Prevent accidental multiple form submissions
    const uploadForm = document.querySelector(
        'form[action*="analyze"]'
    );

    if (uploadForm) {
        uploadForm.addEventListener("submit", function () {
            const submitButton = uploadForm.querySelector(
                'button[type="submit"]'
            );

            if (submitButton) {
                submitButton.disabled = true;
                submitButton.textContent = "Processing...";
            }
        });
    }

});
