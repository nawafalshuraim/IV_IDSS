import numpy as np
import matplotlib.pyplot as plt
import cv2
from skimage.morphology import skeletonize
from datetime import datetime

from data_driven.loader import load_images_from_db
from data_driven.preprocessing import preprocess_image
from data_driven.vein_detection import frangi_vessel_filter
from idss.vein_features import extract_vein_features
from knowledge_driven.artery_rules import RuleBasedVeinClassifier
from utils.visualization import overlay_veins_clinical, create_clinical_panel, create_simple_overlay


def main():
        
    # Initialize Knowledge-Based Engine
    classifier = RuleBasedVeinClassifier()

    db_path = "data/raw/dorsalhandveins/DorsalHandVeins_DB1"
    samples = load_images_from_db(db_path, max_images=3)

    for idx, (path, img) in enumerate(samples):
        print(f"\n{'='*60}")
        print(f"Processing Image {idx+1}: {path}")
        print(f"{'='*60}")
        
        # Preprocess
        enhanced = preprocess_image(img)
        vessel_map = frangi_vessel_filter(enhanced)

        # Binary vessel mask
        thr = np.percentile(vessel_map, 92)
        vein_mask = (vessel_map > thr).astype(np.uint8)

        vein_mask = cv2.morphologyEx(
            vein_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        vein_mask = cv2.morphologyEx(
            vein_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )

        # Skeletonize
        vein_mask = skeletonize(vein_mask > 0).astype(np.uint8)

        # HARD anatomical ROI
        h, w = vein_mask.shape
        vein_mask[:int(0.15 * h), :] = 0      # wrist top
        vein_mask[int(0.80 * h):, :] = 0      # fingertips
        vein_mask[:, :int(0.15 * w)] = 0      # left edge
        vein_mask[:, int(0.85 * w):] = 0      # right edge

        # Remove short branches
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            vein_mask.astype(np.uint8), connectivity=8
        )

        min_length = 80
        clean = np.zeros_like(vein_mask)

        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_length:
                clean[labels == i] = 1

        vein_mask = clean

        # Feature extraction
        veins = extract_vein_features(vein_mask, vein_mask.shape)
        print(f"Total veins extracted: {len(veins)}")

        safe_veins = []
        for v in veins:
            decision = classifier.classify(v)   # KNOWLEDGE-BASED DECISION

            if decision == "SAFE":
                v["score"] = 0.5 * v["length"] + 0.4 * v["straightness"]
                safe_veins.append(v)
        
        print(f"Safe veins identified: {len(safe_veins)}")

        # Select best vein
        best_vein_id = None
        if safe_veins:
            best_vein = max(safe_veins, key=lambda v: v["score"])
            best_vein_id = best_vein["id"]
            print(f"Best vein ID: {best_vein_id}")
            print(f"  - Length: {best_vein['length']:.1f}")
            print(f"  - Straightness: {best_vein['straightness']:.2f}")
            print(f"  - Score: {best_vein['score']:.2f}")

        vein_labels = {
            v["id"]: ("BEST" if v["id"] == best_vein_id else "SAFE")
            for v in safe_veins
        }

        # Enhanced clinical visualization
        overlay = overlay_veins_clinical(
            enhanced,
            vein_mask,
            vein_labels
        )
        
        patient_info = {
            'id': f'P-{idx+1:03d}',
            'date': datetime.now().strftime('%Y-%m-%d %H:%M')
        }
        
        fig = create_clinical_panel(
            img=img,
            enhanced=enhanced,
            overlay=overlay,
            safe_veins=safe_veins,
            best_vein_id=best_vein_id,
            vein_mask=vein_mask,
            patient_info=patient_info
        )
        
        # Save the report
        output_filename = f"iv_site_report_patient_{idx+1}.png"
        fig.savefig(output_filename, dpi=200, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print(f"✓ Report saved: {output_filename}")
        
        plt.show()

    print(f"\n{'='*60}")
    print("All images processed successfully.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()