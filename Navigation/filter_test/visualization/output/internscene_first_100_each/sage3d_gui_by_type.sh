#!/bin/bash
# One SAGE-3D scene per design_type — open in Isaac Sim GUI.
# Usage: cd /home/user/jingwen/SpatialGym/Navigation/scene_test/sage3d_scene && ./sage3d_gui_by_type.sh [type]
#   No arg: print all commands.   With type: run GUI for that type (e.g. "Restaurant", "Airbnb rental").

SAGE3D_ROOT="/home/user/jingwen/Data/scene_assets/SAGE-3D"
RUN_TEST="/home/user/jingwen/SpatialGym/Navigation/scene_test/sage3d_scene/run_test_sage3d.sh"

DATA=$(cat <<'DATAEND'
Airbnb rental|0057_839904
Amusement Park|0072_839933
Art Gallery|0049_839890
Art Museum|0207_840167
Art Studio|0111_839997
Auto Expo|0053_839897
Auto Show|0630_840171
Bakery|0005_840050
Banquet Hall|0066_839900
Bar|0051_839903
Barbershop|0096_839964
Basketball Training Center|0139_840055
Beauty Salon|0039_839888
Beverage Bar Counter|0006_840125
Billiards Room|0067_839906
Board and Card Game Room|0056_839909
Brainstorming Area|0198_840131
Bridal Boutique|0145_840062
Bubble Tea Shop|0002_839955
Café|0035_839883
Children's Playground|0105_839986
Cinema|0008_840170
Communal Lounge|0022_840117
Concert Hall|0048_839893
Conference Hall|0050_839902
Conference Room|0033_839873
Dance Studio|0055_839910
Dental Clinic|0108_839984
Educational institution|0047_839892
Exhibition Hall|0098_839977
Fencing Hall|0095_839969
Flea Market|0021_840074
Foot spa|0078_839944
Go-Kart Track|0208_840166
Gym|0200_840150
Hair Salon|0010_840154
High-End Gym Design|0103_839980
Hotel Lobby|0416_840042
Infusion Hall|0037_839879
Innovation Lab|0158_840077
Karaoke|0007_840137
Karaoke Bar|0076_839931
Karting Circuit|0046_839894
Kindergarten|0086_839945
Library|0026_839976
Livestream Studio|0165_840085
Murder Mystery Studio|0028_839947
Museum|0107_839992
Office|0059_839917
Office Discussion Area|0073_839935
Optical Store|0004_840011
Parking Lot|0415_840048
Pet Shop|0058_839911
Pharmacy|0092_839967
Phlebotomy Room|0188_840119
Property Sales Center|0029_839939
Public Shower Room|0081_839958
Reading Room|0023_840016
Recording studio|0061_839919
Restaurant|0001_839920
Sales Center|0184_840116
Sanatorium|0140_840041
Shared Kitchen|0177_840100
Shared Lounge|0034_839886
Shopping Mall|0040_839882
Showroom|0204_840158
Supermarket|0044_839926
Swimming Pool|0080_839950
Tea Room|0403_840133
Teahouse|0043_839876
Team Break Room (Pantry)|0003_839989
Tobacco Shop|0149_840070
Travel Agency|0182_840104
DATAEND
)

run_one() {
  local scene_dir="$SAGE3D_ROOT/$1"
  if [ ! -d "$scene_dir" ]; then echo "Missing: $scene_dir"; return 1; fi
  "$RUN_TEST" --scene_dir "$scene_dir"
}

if [ -z "$1" ]; then
  echo "Run from: cd /home/user/jingwen/SpatialGym/Navigation/scene_test/sage3d_scene"
  echo ""
  echo "$DATA" | while IFS='|' read -r typ folder; do
    echo "# $typ"
    echo "  ./run_test_sage3d.sh --scene_dir $SAGE3D_ROOT/$folder"
  done
  exit 0
fi

key="$1"
folder=$(echo "$DATA" | while IFS='|' read -r typ f; do [ "$typ" = "$key" ] && echo "$f" && break; done)
if [ -n "$folder" ]; then
  run_one "$folder"
else
  echo "Unknown type: $key"
  echo "Known types:"
  echo "$DATA" | while IFS='|' read -r typ f; do echo "  $typ"; done
  exit 1
fi
