"""U-Net model, losses and metrics."""
import keras
import tensorflow as tf
from keras import layers


def conv_block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return x


def build_unet(input_size=(384, 384, 3), base_filters=16, depth=4):
    """Classic U-Net encoder/decoder with skip connections and batch norm."""
    inputs = keras.Input(input_size)
    x = inputs
    skips = []
    for level in range(depth):
        x = conv_block(x, base_filters * 2 ** level)
        skips.append(x)
        x = layers.MaxPooling2D()(x)

    x = conv_block(x, base_filters * 2 ** depth)
    x = layers.SpatialDropout2D(0.2)(x)

    for level in reversed(range(depth)):
        x = layers.Conv2DTranspose(base_filters * 2 ** level, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skips[level]])
        x = conv_block(x, base_filters * 2 ** level)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="scratch_unet")


@keras.saving.register_keras_serializable(package="phone_defect")
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    return (2.0 * intersection + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)


@keras.saving.register_keras_serializable(package="phone_defect")
def bce_dice_loss(y_true, y_pred):
    """Scratches cover <1% of pixels; Dice keeps the model from predicting all-background."""
    bce = keras.losses.binary_crossentropy(tf.cast(y_true, tf.float32), y_pred)
    return tf.reduce_mean(bce) + (1.0 - dice_coef(y_true, y_pred))


def compile_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=bce_dice_loss,
        metrics=[dice_coef, keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5, name="iou")],
    )
    return model


def load_trained_model(path):
    return keras.models.load_model(path, compile=False)
