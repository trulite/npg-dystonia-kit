// ============================================================================
// Pillow-Safe 2-Piece Adjustable Open-Front TPU Neckband (dystonicCP + EMG)
// Prints FLAT in two mirror halves (~135 mm each, fits any small 3D printer).
// Joined behind the neck by a soft 1 mm flat micro-Velcro bridge (±5 cm size).
// ============================================================================

arm_len        = 135.0;  // Length of each side arm (left & right)
arm_width      = 20.0;   // Band height/width
arm_thick      = 1.5;    // Ultra-thin soft 85A/95A TPU

// 3x Dry EMG Domes + 1x VibZ+ Haptic Coin per side arm
pad_diam       = 7.2;
pad_rim_diam   = 10.0;
pad_rim_h      = 0.9;
vibz_diam      = 10.4;   // Fits standard 10 mm coin LRA / ERM VibZ+ motor
vibz_depth     = 2.6;

// Front Collarbone Wireless Pod Pocket (only on Left arm, clear of pillow!)
pod_l          = 28.0;
pod_w          = 18.0;
pod_h          = 7.5;
pod_wall       = 1.5;

// Rear Flat Micro-Velcro Slot (zero hard buckle behind neck!)
velcro_slot_w  = 16.0;
velcro_slot_l  = 2.8;

$fn = 48;

module rounded_bar(l, w, h, r=5.0) {
    hull() {
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * (l/2 - r), sy * (w/2 - r), 0])
                cylinder(h=h, r=r);
        }
    }
}

module side_arm(has_pod=true) {
    difference() {
        union() {
            rounded_bar(arm_len, arm_width, arm_thick, r=6.0);
            // 3 EMG pad bezels on inner skin-contact side (Z+)
            for (px = [-32, -10, 12]) {
                translate([px, 0, arm_thick])
                    cylinder(h=pad_rim_h, d=pad_rim_diam);
            }
            // VibZ+ haptic coin housing (side of neck, gentle low profile)
            translate([34, 0, arm_thick])
                cylinder(h=1.8, d=vibz_diam + 3.0);

            // Tiny wireless pod pocket at FRONT tip (X = -arm_len/2 + 18)
            if (has_pod) {
                translate([-arm_len/2 + 4, -(pod_w + 2*pod_wall)/2, -pod_h])
                    cube([pod_l + 2*pod_wall, pod_w + 2*pod_wall, pod_h + 0.2]);
            }
        }

        // EMG dome press-fit sockets + wire pass-through
        for (px = [-32, -10, 12]) {
            translate([px, 0, 0.5])
                cylinder(h=arm_thick + pad_rim_h + 1.0, d=pad_diam);
            translate([px, 0, -0.5])
                cylinder(h=arm_thick + 1.0, d=2.0);
        }

        // VibZ+ coin recess
        translate([34, 0, arm_thick + 1.8 - vibz_depth])
            cylinder(h=vibz_depth + 1.0, d=vibz_diam);
        translate([34, 0, -0.5])
            cylinder(h=arm_thick + 2.0, d=2.5);

        // Front pod cavity
        if (has_pod) {
            translate([-arm_len/2 + 4 + pod_wall, -pod_w/2, -pod_h - 0.4])
                cube([pod_l, pod_w, pod_h + 0.6]);
        }

        // Outer recessed wire channel from rear VibZ+ to front pod
        translate([-arm_len/2 + 24, -1.4, -0.1])
            cube([arm_len - 46, 2.8, 0.85]);

        // Breathable flex-slits along edges
        for (x = [-20 : 6.0 : 48]) {
            if (abs(x - 34) > 8) {
                for (sy = [-1, 1]) {
                    translate([x - 0.7, sy * (arm_width/2 - 3.0) - 1.8, -0.5])
                        cube([1.4, 3.6, arm_thick + 1.0]);
                }
            }
        }

        // Rear micro-Velcro bridge slot (X = +arm_len/2 - 8)
        translate([arm_len/2 - 8.0 - velcro_slot_l/2, -velcro_slot_w/2, -0.5])
            cube([velcro_slot_l, velcro_slot_w, arm_thick + 1.0]);
    }
}

// Lay both mirror halves flat side-by-side on the print bed!
translate([0,  16, 0]) side_arm(has_pod=true);
translate([0, -16, 0]) mirror([0, 1, 0]) side_arm(has_pod=false);
