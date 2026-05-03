import os

def rename_images(folder_path, base_name="licenseplate"):
    """
    Renames all images in the specified folder to a sequential format.
    Example: licenseplate1.png, licenseplate2.png, etc.
    """
    # Check if folder exists
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found in the current directory.")
        return

    # List all files in the folder
    files = os.listdir(folder_path)
    
    # Filter for common image files
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.webp')
    images = [f for f in files if f.lower().endswith(image_extensions)]
    
    # Sort images to maintain a consistent order
    images.sort()
    
    if not images:
        print(f"No images found in '{folder_path}'.")
        return

    print(f"Found {len(images)} images in '{folder_path}'. Starting rename...")

    # Iterate and rename
    for i, filename in enumerate(images, start=1):
        old_path = os.path.join(folder_path, filename)
        
        # Construct new filename with .png extension as requested
        new_filename = f"{base_name}{i}.png"
        new_path = os.path.join(folder_path, new_filename)
        
        # Skip if the file is already named correctly (prevents errors if script is run twice)
        if old_path == new_path:
            continue

        try:
            os.rename(old_path, new_path)
            print(f"Successfully renamed: {filename} -> {new_filename}")
        except Exception as e:
            print(f"Error renaming {filename}: {e}")

    print("\nRenaming complete!")

if __name__ == "__main__":
    # Target folder name
    target_folder = "train"
    rename_images(target_folder)
