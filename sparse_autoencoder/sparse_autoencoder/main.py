import numpy as np
import os
import glob

# תעדכן את הנתיב לתיקיית הטסטים שלך
test_dir = "/groups/azencot_group/LTX-video/group_00_shard/shard_test" 

files = sorted(glob.glob(os.path.join(test_dir, "test_t*.data.fp16.npy")))
print(f"Found {len(files)} files.")

if len(files) >= 2:
    f1_path = files[0]
    f2_path = files[1]
    
    print(f"Comparing:\n1. {os.path.basename(f1_path)}\n2. {os.path.basename(f2_path)}")
    
    # טעינה בסיסית (רק ההתחלה כדי לא להעמיס על הזיכרון)
    arr1 = np.memmap(f1_path, dtype=np.float16, mode='r')
    arr2 = np.memmap(f2_path, dtype=np.float16, mode='r')
    
    # בדיקה האם הם זהים לחלוטין
    if arr1.shape != arr2.shape:
        print("Different shapes!")
    else:
        # בדיקת 1000 האיברים הראשונים
        are_equal = np.array_equal(arr1[:1000], arr2[:1000])
        print(f"Are the first 1000 elements identical? {are_equal}")
        
        if are_equal:
            print(">>> Mismatch found! The files contain identical data. <<<")
        else:
            print("The files contain different data.")