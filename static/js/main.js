// Main JavaScript for AI Urban Change Detection

document.addEventListener('DOMContentLoaded', function() {
    console.log('AI Urban Change Detection System Loaded');
});

/**
 * Setup upload area with drag and drop functionality
 */
function setupUploadArea(uploadAreaId, inputId, previewId) {
    const uploadArea = document.getElementById(uploadAreaId);
    const input = document.getElementById(inputId);
    const preview = document.getElementById(previewId);
    const placeholder = uploadArea.querySelector('.upload-placeholder');
    
    // Prevent clicking on the input itself from triggering the upload area click
    input.addEventListener('click', (e) => {
        e.stopPropagation();
    });
    
    // Click to upload - only trigger if clicking on the area, not the input
    uploadArea.addEventListener('click', (e) => {
        // Don't trigger if clicking directly on the input
        if (e.target !== input) {
            input.click();
        }
    });
    
    // File selected - handle change event properly
    input.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            // Validate file before displaying
            if (validateFile(file)) {
                displayPreview(file, preview, placeholder);
            } else {
                // Reset input if validation fails
                input.value = '';
            }
        }
    }, false); // Use capture phase to ensure event is caught
    
    // Also listen for input event as backup
    input.addEventListener('input', (e) => {
        const file = e.target.files[0];
        if (file && validateFile(file)) {
            displayPreview(file, preview, placeholder);
        }
    }, false);
    
    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        e.stopPropagation();
        uploadArea.style.borderColor = '#0d6efd';
        uploadArea.style.backgroundColor = '#e7f3ff';
    });
    
    uploadArea.addEventListener('dragleave', (e) => {
        e.preventDefault();
        e.stopPropagation();
        uploadArea.style.borderColor = '#dee2e6';
        uploadArea.style.backgroundColor = '';
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        e.stopPropagation();
        uploadArea.style.borderColor = '#dee2e6';
        uploadArea.style.backgroundColor = '';
        
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            // Create a new FileList-like object and assign it
            const dataTransfer = new DataTransfer();
            dataTransfer.items.add(file);
            input.files = dataTransfer.files;
            
            // Trigger change event manually to ensure it fires
            const changeEvent = new Event('change', { bubbles: true });
            input.dispatchEvent(changeEvent);
        }
    });
}

/**
 * Display image preview
 */
function displayPreview(file, preview, placeholder) {
    if (file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            preview.src = e.target.result;
            preview.style.display = 'block';
            placeholder.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }
}

/**
 * Show success message
 */
function showSuccess(message) {
    const alertDiv = document.createElement('div');
    alertDiv.className = 'alert alert-success alert-dismissible fade show';
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    document.body.insertBefore(alertDiv, document.body.firstChild);
    
    // Auto dismiss after 5 seconds
    setTimeout(() => {
        alertDiv.remove();
    }, 5000);
}

/**
 * Show error message
 */
function showError(message) {
    const alertDiv = document.createElement('div');
    alertDiv.className = 'alert alert-danger alert-dismissible fade show';
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    document.body.insertBefore(alertDiv, document.body.firstChild);
    
    // Auto dismiss after 5 seconds
    setTimeout(() => {
        alertDiv.remove();
    }, 5000);
}

/**
 * Format file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

/**
 * Validate file
 */
function validateFile(file) {
    const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg'];
    const maxSize = 16 * 1024 * 1024; // 16MB
    
    if (!allowedTypes.includes(file.type)) {
        showError('Invalid file type. Please upload PNG, JPG, or JPEG files.');
        return false;
    }
    
    if (file.size > maxSize) {
        showError('File size exceeds 16MB limit.');
        return false;
    }
    
    return true;
}

/**
 * Add fade-in animation to elements
 */
function addFadeInAnimation() {
    const elements = document.querySelectorAll('.card, .hero-section, .step-number');
    elements.forEach((el, index) => {
        setTimeout(() => {
            el.classList.add('fade-in');
        }, index * 100);
    });
}

// Initialize animations on page load
document.addEventListener('DOMContentLoaded', addFadeInAnimation);


