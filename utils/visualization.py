import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D


def overlay_veins_clinical(background_img, skeleton, vein_labels, alpha=0.85):

    # Convert to RGB
    overlay = cv2.cvtColor(background_img, cv2.COLOR_GRAY2RGB)
    
    COLOR_MAP = {
    "BEST":   (255, 215, 0),   # Yellow
    "SAFE":   (0, 200, 255),   # Blue
    "AVOID":  (255, 0, 0),     # Red
    "CAUTION":(255, 0, 0),     # Red
    }

    
    # Slightly thicker lines but still thin and clean
    THICKNESS_MAP = {
        "BEST": 2,    # Thin line for optimal vein
        "SAFE": 1,    # Same thin line for safe veins
        "ARTERY": 1,  # Thin line for arteries
    }
    
    num_labels, labels = cv2.connectedComponents(
        skeleton.astype(np.uint8), connectivity=8
    )
    
    # Create a clean drawing overlay
    line_overlay = np.zeros_like(overlay)
    
    # Draw each vein component
    for comp_id in range(1, num_labels):
        label = vein_labels.get(comp_id)
        if label not in COLOR_MAP:
            continue
        
        # Get mask for this vein
        mask = (labels == comp_id).astype(np.uint8)
        
        # Slightly dilate to create thin but visible lines
        kernel = np.ones((THICKNESS_MAP[label], THICKNESS_MAP[label]), np.uint8)
        mask_dilated = cv2.dilate(mask, kernel, iterations=1)
        
        # Apply color to this vein
        color = COLOR_MAP[label]
        line_overlay[mask_dilated > 0] = color
    
    # Blend with original image
    overlay = cv2.addWeighted(overlay, 1-alpha, line_overlay, alpha, 0)
    
    return overlay.astype(np.uint8)


def create_clinical_panel(img, enhanced, overlay, safe_veins, best_vein_id, 
                         vein_mask, patient_info=None):

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Add title with clinical context
    fig.suptitle('IV Site Selection - Clinical Decision Support System', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # ==================== TOP ROW ====================
    
    # 1. Original Image
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Hand Image', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # 2. Preprocessed with vessel enhancement
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(enhanced, cmap='gray')
    ax2.set_title('Enhanced Vessel Visibility', fontsize=12, fontweight='bold')
    ax2.axis('off')
    
    # 3. Detected vein network (skeleton)
    ax3 = fig.add_subplot(gs[0, 2])
    vein_display = np.zeros((*vein_mask.shape, 3), dtype=np.uint8)
    vein_display[vein_mask > 0] = [255, 255, 255]
    ax3.imshow(vein_display)
    ax3.set_title('Extracted Vein Network', fontsize=12, fontweight='bold')
    ax3.axis('off')
    
    # ==================== BOTTOM ROW ====================
    
    # 4. Clinical recommendation (main visualization)
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.imshow(overlay)
    ax4.set_title('Recommended IV Site Selection', fontsize=14, fontweight='bold', 
                  pad=15)
    ax4.axis('off')
    
    # Add legend with clinical meaning
    legend_elements = [
        Line2D([0], [0], color='#00C8FF', linewidth=6, label='SAFE VEINS - IV Insertion Sites'),
        Line2D([0], [0], color='#FF0000', linewidth=6, label='ARTERIES - Avoid')
    ]
    ax4.legend(handles=legend_elements, loc='upper right', fontsize=11, 
              framealpha=0.9, edgecolor='black', fancybox=True)
    
    # Mark the best vein with an indicator
    if best_vein_id is not None:
        for v in safe_veins:
            if v["id"] == best_vein_id:
                cy, cx = v["centroid"]
                circle = Circle((cx, cy), 30, color='#FFFF00', fill=False, 
                              linewidth=3, linestyle='-')
                ax4.add_patch(circle)
                ax4.plot(cx, cy, 'w*', markersize=20, markeredgecolor='black', 
                        markeredgewidth=1.5)
                ax4.annotate('OPTIMAL\nINSERTION', xy=(cx, cy), 
                           xytext=(cx + 50, cy - 50),
                           fontsize=10, fontweight='bold', color='white',
                           bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFD700', 
                                   edgecolor='white', linewidth=2),
                           arrowprops=dict(arrowstyle='->', color='white', 
                                         linewidth=2, connectionstyle='arc3,rad=0.3'))
                break
    
    # 5. Clinical assessment panel
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    
    # Create assessment text
    assessment_text = "═══ ASSESSMENT ═══\n\n"
    
    if patient_info:
        assessment_text += f"Patient ID: {patient_info.get('id', 'N/A')}\n"
        assessment_text += f"Scan Date: {patient_info.get('date', 'N/A')}\n\n"
    
    assessment_text += f"━━━ VEIN ANALYSIS ━━━\n"
    assessment_text += f"Total Veins Detected: {len(safe_veins)}\n"
    
    if best_vein_id is not None:
        best = next(v for v in safe_veins if v["id"] == best_vein_id)
        assessment_text += f"\n✓ OPTIMAL SITE IDENTIFIED\n"
        assessment_text += f"  • Length: {best['length']:.1f}mm\n"
        assessment_text += f"  • Straightness: {best['straightness']:.2f}\n"
        assessment_text += f"  • Depth Score: {best.get('depth_score', 'N/A')}\n"
        assessment_text += f"  • Confidence: {best['score']:.2f}\n"
    else:
        assessment_text += f"\n⚠ NO OPTIMAL SITE\n"
        assessment_text += f"  Consider alternative access\n"
    
    assessment_text += f"\n━━━ ALTERNATIVES ━━━\n"
    assessment_text += f"Acceptable Sites: {len([v for v in safe_veins if v['id'] != best_vein_id])}\n"
    
    assessment_text += f"\n━━━ RECOMMENDATIONS ━━━\n"
    assessment_text += "• Use 20-22G catheter\n"
    assessment_text += "• Prepare site with antiseptic\n"
    assessment_text += "• Insert at 15-30° angle\n"
    
    # Display assessment in a box
    bbox_props = dict(boxstyle='round,pad=1', facecolor='#f0f0f0', 
                     edgecolor='#333333', linewidth=2)
    ax5.text(0.5, 0.5, assessment_text, fontsize=9, family='monospace',
            verticalalignment='center', horizontalalignment='center',
            bbox=bbox_props, transform=ax5.transAxes)
    
    plt.tight_layout()
    return fig


def create_simple_overlay(img, enhanced, overlay, safe_veins, best_vein_id):

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Enhanced
    axes[1].imshow(enhanced, cmap='gray')
    axes[1].set_title('Preprocessed', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Clinical overlay with legend
    axes[2].imshow(overlay)
    axes[2].set_title('IV Site Decision Support', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    # Add legend
    legend_elements = [
        Line2D([0], [0], color='#00C8FF', linewidth=4, label='SAFE VEINS'),
        Line2D([0], [0], color='#FF0000', linewidth=4, label='ARTERIES - Avoid')
    ]
    axes[2].legend(handles=legend_elements, loc='upper right', fontsize=9, 
                  framealpha=0.9)
    
    # Mark best vein
    if best_vein_id is not None:
        for v in safe_veins:
            if v["id"] == best_vein_id:
                cy, cx = v["centroid"]
                axes[2].plot(cx, cy, 'w*', markersize=15, 
                           markeredgecolor='black', markeredgewidth=1)
                break
    
    plt.tight_layout()
    return fig


def export_clinical_report(fig, output_path, dpi=300):
    """
    Export high-resolution clinical report.
    
    Args:
        fig: matplotlib Figure object
        output_path: Path to save the image
        dpi: Resolution (default 300 for print quality)
    """
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', 
               facecolor='white', edgecolor='none')
    print(f"✓ Clinical report exported to: {output_path}")