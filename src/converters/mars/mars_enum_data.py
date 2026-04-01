from enum import Enum


class ValueType(Enum):
    """
    Basic data types
    """

    # Constant
    CONSTANT = 0
    # 2D Constant
    CONSTANT_VEC2 = 1
    # 3D Constant
    CONSTANT_VEC3 = 2
    # 4D Constant
    CONSTANT_VEC4 = 3
    # Random
    RANDOM = 4
    # Lines
    LINES = 5
    # Curve
    CURVE = 6
    # Bezier path
    BEZIER_PATH = 7
    # Color
    RGBA_COLOR = 8
    # Gradient color
    GRADIENT_COLOR = 9
    # Mask shape point set
    SHAPE_POINTS = 10
    # Mask shape split
    SHAPE_SPLITS = 11
    # Line path
    LINEAR_PATH = 12
    # Multi-color
    COLORS = 13


class ItemType(Enum):
    """
    Element types
    """

    # Error element
    BASE = "0"
    # Layer element
    SPRITE = "1"
    # Particle element
    PARTICLE = "2"
    # Null node element
    NULL = "3"
    # Interaction element
    INTERACT = "4"
    # Plugin element
    PLUGIN = "5"
    # Model element
    MODEL = "6"
    # Pre-composition element
    COMPOSITION = "7"
    # Filter layer
    FILTER = "8"


class ItemEndBehavior(Enum):
    """
    Element end behavior
    """

    # Destroy
    DESTROY = 0
    # Continue playing
    FORWARD = 4
    # Loop
    LOOP = 5


class CompositionEndBehavior(Enum):
    """
    Composition end behavior
    """

    # Destroy
    DESTROY = 0
    # Pause
    PAUSE = 1
    # Continue playing
    FORWARD = 2
    # Destroy and keep last frame
    PAUSE_DESTROY = 3
    # Freeze
    FREEZE = 4
    # Loop
    RESTART = 5


class ParticleShapeType(Enum):
    """
    Particle emitter shape
    """

    # None
    NONE = 0
    # Sphere
    SPHERE = 1
    # Cone
    CONE = 2
    # Hemisphere
    HEMISPHERE = 3
    # Circle
    CIRCLE = 4
    # Donut
    DONUT = 5
    # Rectangle
    RECTANGLE = 6
    # Rectangle edge
    RECTANGLE_EDGE = 7
    # Line
    EDGE = 8
    # Texture
    TEXTURE = 9


class MaskMode(Enum):
    """
    Mask mode
    """

    # No mask
    NONE = 0
    # Mask
    MASK = 1
    # Obscured
    OBSCURED = 2
    # Reverse obscured
    REVERSE_OBSCURED = 3


class PluginType(Enum):
    """
    Plugin type
    """

    # Gyroscope
    GYROSCOPE = 0


class CompositionCheckErrorCode(Enum):
    """
    Result Code:
    0: success
    1: composition num != 1
    2: composition time != 2
    3: width height is not 400
    4: do not support 3d model (include camera animation)
    5: do not support spine
    6: camera parameter is not standard
    7: camera location is not [0,0,8]
    8: gravity in z is not 0
    9: direction in z is not 0
    10: do not support Z axis transform
    11: do not support orbitalX and orbitalY movement
    12: do not support Z axis movement
    13: render parse should >= 0
    """

    SUCCESS = 0
    COMP_NUM_ERR = 1
    COMP_TIME_ERR = 2
    COMP_SIZE_ERR = 3
    SUPPORT_MODEL_ERR = 4
    SUPPORT_SPINE_ERR = 5
    CAMERA_PARAM_ERR = 6
    CAMERA_LOC_ERR = 7
    GRAVITY_IN_Z_ERR = 8
    DIRECTION_IN_Z_ERR = 9
    PATH_IN_Z_ERR = 10
    ORBIT_IN_Z_ERR = 11
    MOVE_IN_Z_ERR = 12
    RENDER_ORDER_ERR = 13
