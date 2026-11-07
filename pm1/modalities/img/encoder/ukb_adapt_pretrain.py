"""Adapt the full RETFound MAE to a retina image set with LoRA (self-supervised reconstruction).

Downloads the base MAE (``YukunZhou/RETFound_mae_natureCFP`` by default) from Hugging Face,
applies LoRA (to modules named ``qkv``/``proj`` in encoder and decoder by default), trains
with random masking on the ``train`` split and evaluates reconstruction on the ``test`` split,
optionally logs to W&B, and periodically saves the LoRA adapters (and optionally a merged
checkpoint) under ``--output_dir``. The final adapters are written to
``<output_dir>[/<wandb_run_name>]/lora_full_mae_adapters_final/`` and are what
``pm1.modalities.img.encoder.img_to_emb --lora-adapter-dir`` expects.

Input layout (``--target_data_dir``):
    <target_data_dir>/phenotypes.csv        # columns: image_id, dataset, split (train/test), ...
    <target_data_dir>/<image_id>.png
Only rows with ``dataset == "ukb"`` are used (``get_dataloader(datasets='ukb', ...)``), so
image ids should look like ``ukb_{left|right}_{sample_id}``.

PM1 used (from the repo root):
    uv run --with peft --with timm --with datasets --with huggingface-hub \\
        python -m pm1.modalities.img.encoder.ukb_adapt_pretrain \\
        --target_data_dir /path/to/retinas --norm_pix_loss --lora_r 16 [--use_wandb]

W&B logging is optional (``--use_wandb``; ``wandb`` is then imported lazily and must be
installed, e.g. ``--with wandb``). Set ``HF_TOKEN`` in ``.env`` if the Hugging Face repo requires authentication.
"""

import argparse
import os

import torch
import torch.optim as optim
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from dotenv import load_dotenv

from pm1.modalities.img.encoder.models_mae import mae_vit_large_patch16
from pm1.modalities.img.utils.dataloader import get_dataloader

wandb = None  # imported lazily in adapt_mae_with_lora() when --use_wandb is set


@torch.no_grad()
def evaluate_reconstruction(model, dataloader, device, mask_ratio, eval_stage_name, use_wandb,
                            args_cli=None, current_epoch_for_wandb=None):
    if dataloader is None:
        print(f"Skipping reconstruction evaluation for stage: {eval_stage_name} (dataloader is None)")
        return None  # Or float('inf') if you prefer for comparisons

    model.eval()
    total_val_loss = 0.0
    num_batches = 0

    # For logging the last batch's images
    last_imgs_batch = None
    last_predicted_pixels_batch = None

    print(f"\n--- Evaluating Reconstruction ({eval_stage_name}) ---")
    with tqdm(dataloader, desc=f"Recon Eval ({eval_stage_name})", unit="batch") as pbar_val:
        for batch_idx, batch_data in enumerate(pbar_val):
            imgs = batch_data['image'].to(device)

            # No AMP context needed for model.eval() unless specifically configured
            loss, predicted_pixels, mask = model(imgs, mask_ratio=mask_ratio)  # model is peft_mae_model or full_mae_model

            total_val_loss += loss.item()
            num_batches += 1
            pbar_val.set_postfix({'loss': f"{loss.item():.4f}"})

            if batch_idx == len(dataloader) - 1:  # Store the last batch
                last_imgs_batch = imgs
                last_predicted_pixels_batch = predicted_pixels

    avg_val_loss = total_val_loss / num_batches if num_batches > 0 else float('inf')
    print(f"--- Avg Recon Loss ({eval_stage_name}): {avg_val_loss:.4f} ---")

    if use_wandb:
        log_data_wandb = {f"val_recon_loss/{eval_stage_name}": avg_val_loss}
        # If current_epoch_for_wandb is provided (meaning it's a per-epoch call or a specific staged call linked to an epoch concept)
        if current_epoch_for_wandb is not None:
            log_data_wandb["epoch"] = current_epoch_for_wandb

        # Use a consistent step for all logs within this evaluation call
        # If it's a per-epoch call, wandb.run.step might have advanced due to training batch logs.
        # For these summary-like eval logs, it's often fine to just use the epoch or a designated step.
        # Or, if current_epoch_for_wandb is related to the global_step from training:
        # step_to_log = current_epoch_for_wandb if current_epoch_for_wandb is not None else wandb.run.step
        wandb.log(log_data_wandb)  # Let wandb use its current step or log with epoch as x-axis

        # Log images:
        # Only log images if it's a per-epoch evaluation (current_epoch_for_wandb is not None)
        # AND the logging interval matches, AND we have image data from the last batch.
        if current_epoch_for_wandb is not None and \
           args_cli is not None and \
           (current_epoch_for_wandb + 1) % args_cli.wandb_log_img_interval == 0 and \
           last_imgs_batch is not None and last_predicted_pixels_batch is not None:
            try:
                # Access unpatchify method correctly for PEFT model
                base_model_for_unpatchify = model.base_model.model if hasattr(model, 'base_model') and hasattr(model.base_model, 'model') else model
                if not hasattr(base_model_for_unpatchify, 'unpatchify'):
                    print(f"Warning: unpatchify method not found on model for image logging in {eval_stage_name}.")
                else:
                    reconstructed_imgs = base_model_for_unpatchify.unpatchify(last_predicted_pixels_batch)

                    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1).to(device)
                    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1).to(device)

                    orig_display_val = (last_imgs_batch * std + mean).clamp(0, 1)
                    recon_display_val = (reconstructed_imgs * std + mean).clamp(0, 1)

                    wandb.log({
                        # Use eval_stage_name in the key to differentiate, or just keep 'val_examples' if epoch differentiates
                        f"val_examples_{eval_stage_name}/original": [wandb.Image(img.cpu())
                                                                     for img in orig_display_val[:args_cli.wandb_num_log_imgs]],
                        f"val_examples_{eval_stage_name}/reconstructed": [wandb.Image(img.cpu())
                                                                          for img in recon_display_val[:args_cli.wandb_num_log_imgs]],
                        "epoch": current_epoch_for_wandb  # Log with epoch to group them
                    })  # Log with the epoch as the step for these image logs
            except Exception as e:
                print(f"Error logging validation images to W&B ({eval_stage_name}): {e}")
                import traceback
                traceback.print_exc()

    return avg_val_loss


def adapt_mae_with_lora(args):
    device = torch.device(args.device)

    # Initialize W&B
    if args.use_wandb:
        global wandb
        import wandb
        run_name = args.wandb_run_name if args.wandb_run_name else None  # Auto-generate if None
        wandb.init(project=args.wandb_project, name=run_name, config=args)
        if run_name is None and wandb.run.name:  # If wandb generated a name
            args.wandb_run_name = wandb.run.name  # Store it for output_dir

    # Update output_dir to be unique if wandb_run_name is set (moved here after wandb.init)
    if args.use_wandb and args.wandb_run_name:
        # Sanitize run name for directory creation
        sane_run_name = "".join(c if c.isalnum() else "_" for c in args.wandb_run_name)
        args.output_dir = os.path.join(args.output_dir, sane_run_name)  # Use a base dir
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Outputs will be saved to: {args.output_dir}")

    # 1. Load pre-trained Full MAE Model from Hugging Face
    print(f"Downloading RETFound MAE from Hugging Face repo: {args.hf_repo_id}, model: {args.hf_model_filename}")

    checkpoint_path = hf_hub_download(repo_id=args.hf_repo_id, filename=args.hf_model_filename)
    print(f"Downloaded checkpoint to: {checkpoint_path}")

    full_mae_model = mae_vit_large_patch16(img_size=args.input_size, norm_pix_loss=args.norm_pix_loss)
    torch.serialization.add_safe_globals([argparse.Namespace])
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    mae_state_dict = checkpoint.get('model', checkpoint)  # MAE checkpoints often use 'model' key

    new_mae_state_dict = {}
    for k, v in mae_state_dict.items():
        if k.startswith('module.'):
            new_mae_state_dict[k[7:]] = v
        else:
            new_mae_state_dict[k] = v
    mae_state_dict = new_mae_state_dict

    msg = full_mae_model.load_state_dict(mae_state_dict, strict=False)
    print(f"Full MAE Model load message: {msg}")
    full_mae_model.to(device)

    # 2. Prepare Target Domain Dataloader
    print("Preparing target domain dataloader...")
    target_dataloader, _ = get_dataloader(data_dir=args.target_data_dir, datasets='ukb', split='train',
                                          conditions_type=None, num_info_cols=7,
                                          batch_size=args.batch_size, dataloader_num_workers=args.num_workers,
                                          resolution=args.input_size)

    # val_dataloader = None
    # if args.target_val_split:
    val_dataloader, _ = get_dataloader(data_dir=args.target_data_dir, datasets='ukb', split='test',
                                       conditions_type=None, num_info_cols=7,
                                       batch_size=args.batch_size, dataloader_num_workers=args.num_workers,
                                       resolution=args.input_size)
    # else:
    # print("No validation split specified. Skipping validation reconstruction evaluation during LoRA training.")

    # Evaluation: Before any adaptation (on original loaded model)
    print("\n--- Evaluating Reconstruction: Original Pre-trained Model ---")
    evaluate_reconstruction(full_mae_model, val_dataloader, device, args.mask_ratio, "original_pretrained", args.use_wandb, args_cli=args)

    # Phase 2: MAE Reconstruction Adaptation with LoRA
    print("--- Starting MAE Reconstruction Adaptation with LoRA ---")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.lora_target_modules.split(',') if args.lora_target_modules else ["qkv", "proj"],  # Target qkv, proj in ViT blocks
        lora_dropout=args.lora_dropout,
        bias="none",  # Usually "none" for LoRA, can be "all" or "lora_only"
        # TaskType can be omitted for general model adaptation
    )

    # Apply LoRA to the full_mae_model. PEFT will find target_modules.
    # This will apply LoRA to both encoder and decoder blocks if they contain target_modules.
    # If you only want to adapt encoder, you'd do:
    # full_mae_model.blocks = get_peft_model(full_mae_model.blocks, lora_config) # and other encoder parts
    # Or more simply, if MaskedAutoencoderViT structure allows easy separation:
    # full_mae_model.encoder_part = get_peft_model(full_mae_model.encoder_part, lora_config)

    # To target specific parts (e.g., only encoder blocks):
    # 1. Make encoder_blocks a PeftModel
    # peft_encoder_blocks = get_peft_model(full_mae_model.blocks, lora_config)
    # full_mae_model.blocks = peft_encoder_blocks
    # (Do similarly for patch_embed if needed, though less common for LoRA)
    # Then ensure optimizer only sees parameters of these PEFT models.

    # For simplicity, let's apply LoRA to the whole model.
    # PEFT will insert adapters where target_modules are found.
    # This means LoRA adapters can be in both encoder and decoder blocks.
    # If you strictly want LoRA ONLY in the encoder, you'd need to apply get_peft_model
    # to just the encoder part of MaskedAutoencoderViT (e.g., self.blocks, self.patch_embed)

    peft_mae_model = get_peft_model(full_mae_model, lora_config)
    peft_mae_model.print_trainable_parameters()
    peft_mae_model.to(device)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, peft_mae_model.parameters()), lr=args.lr)

#    # For W&B: log gradients and model topology if desired
#     if args.use_wandb:
#         wandb.watch(peft_mae_model, log_freq=100, log='all') # Log gradients and parameters
    best_val_loss = float('inf')
    global_step = 0
    for epoch in range(args.epochs):
        peft_mae_model.train()
        epoch_loss_sum = 0.0

        with tqdm(target_dataloader, desc=f"Epoch {epoch+1}/{args.epochs} (LoRA Adapt)", unit="batch") as pbar:
            for batch_idx, batch_data in enumerate(pbar):
                imgs = batch_data['image'].to(device)  # Access 'image' from the collate_fn dictionary
                optimizer.zero_grad()

                # forward returns a tuple (loss, predicted_pixels, mask)
                loss, predicted_pixels, mask = peft_mae_model(imgs, mask_ratio=args.mask_ratio)

                loss.backward()
                optimizer.step()

                # update running totals
                batch_loss = loss.item()
                epoch_loss_sum += batch_loss
                global_step += 1

                pbar.set_postfix({'batch_loss': f"{batch_loss:.4f}",
                                  'avg_loss': f"{epoch_loss_sum / (batch_idx + 1):.4f}"})

                if args.use_wandb:
                    wandb.log({"train/batch_loss": batch_loss, "epoch": epoch + (batch_idx+1)/len(target_dataloader), "global_step": global_step})

        avg_epoch_loss = epoch_loss_sum / len(target_dataloader) if len(target_dataloader) > 0 else 0
        print(f"--- Epoch [{epoch+1}/{args.epochs}] Finished. Avg Recon Loss: {avg_epoch_loss:.4f} ---")

        if args.use_wandb:
            wandb.log({"train/avg_epoch_loss": avg_epoch_loss, "epoch": epoch + 1, "global_step": global_step})
            # Optional: Log some reconstructed images to W&B
            if (epoch + 1) % args.wandb_log_img_interval == 0 and len(imgs) > 0:
                try:
                    # Unpatchify and prepare for wandb.Image
                    # The MaskedAutoencoderViT has unpatchify
                    reconstructed_imgs = peft_mae_model.base_model.model.unpatchify(predicted_pixels)  # Access original model for unpatchify

                    # Denormalize for visualization (assuming ImageNet norm)
                    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
                    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

                    orig_display = (imgs * std + mean).clamp(0, 1)
                    recon_display = (reconstructed_imgs * std + mean).clamp(0, 1)

                    # Create masked image for display
                    mask_display = mask.unsqueeze(-1).repeat(1, 1, peft_mae_model.base_model.model.patch_embed.patch_size[0]**2 * 3)
                    mask_display = peft_mae_model.base_model.model.unpatchify(mask_display)
                    masked_input_display = imgs * (1 - mask_display)

                    wandb.log({
                        "examples/original": [wandb.Image(img) for img in orig_display[:args.wandb_num_log_imgs]],
                        "examples/masked_input": [wandb.Image(img) for img in masked_input_display[:args.wandb_num_log_imgs]],
                        "examples/reconstructed": [wandb.Image(img) for img in recon_display[:args.wandb_num_log_imgs]],
                        "global_step": global_step, "epoch": epoch + 1
                    })
                except Exception as e:
                    print(f"Error logging images to W&B: {e}")

        if (epoch + 1) % args.save_interval == 0 or (epoch + 1) == args.epochs:
            lora_save_path = os.path.join(args.output_dir, f"lora_full_mae_adapters_epoch_{epoch+1}")
            print(f"Saving LoRA adapters to {lora_save_path}")
            peft_mae_model.save_pretrained(lora_save_path)
            if args.use_wandb:  # Save LoRA adapters as W&B artifact
                try:
                    wandb.save(os.path.join(lora_save_path, "*"))  # Save files in the directory
                except Exception as e:
                    print(f"Could not save LoRA to W&B artifacts: {e}")

    print("--- MAE Reconstruction Adaptation with LoRA Finished ---")

    final_lora_save_path = os.path.join(args.output_dir, "lora_full_mae_adapters_final")
    peft_mae_model.save_pretrained(final_lora_save_path)
    print(f"Final LoRA adapters for MAE saved to {final_lora_save_path}")
    if args.use_wandb:
        try:
            wandb.save(os.path.join(final_lora_save_path, "*"))
        except Exception as e:
            print(f"Could not save final LoRA to W&B artifacts: {e}")

    if args.save_merged_model:  # Changed from save_merged_encoder
        print("Merging LoRA weights into the MAE model...")
        merged_mae_model = peft_mae_model.merge_and_unload()
        merged_model_path = os.path.join(args.output_dir, "adapted_full_mae_merged.pth")
        torch.save(merged_mae_model.state_dict(), merged_model_path)
        print(f"Full adapted MAE model saved to {merged_model_path}")
        # To get just the encoder part after merging for downstream tasks:
        # adapted_encoder_state_dict = {k: v for k, v in merged_mae_model.state_dict().items() if not k.startswith('decoder_')}
        # (or more precisely based on MaskedAutoencoderViT's parameter names for encoder parts)
        # torch.save(adapted_encoder_state_dict, os.path.join(args.output_dir, "adapted_encoder_only_from_merged_mae.pth"))
        if args.use_wandb:
            try:
                wandb.save(merged_model_path)
            except Exception as e:
                print(f"Could not save merged model to W&B artifacts: {e}")

    if args.use_wandb:
        wandb.finish()
    print("Adaptation process complete.")


if __name__ == '__main__':
    load_dotenv()
    parser = argparse.ArgumentParser('Full MAE Adaptation with LoRA')

    # Model and Data Paths
    parser.add_argument('--hf_repo_id', type=str, default="YukunZhou/RETFound_mae_natureCFP", help="Hugging Face repo ID for the MAE model")
    parser.add_argument('--hf_model_filename', type=str, default="RETFound_mae_natureCFP.pth", help="Filename of the model in the HF repo")
    parser.add_argument('--output_dir', type=str, default='./ukb_adapt_output')

    parser.add_argument('--target_data_dir', type=str, required=True, help="Path to the target domain data directory")

    # MAE and Model Params

    parser.add_argument('--input_size', type=int, default=224)
    parser.add_argument('--norm_pix_loss', action='store_true', help='Use pixel normalization for loss (as in original MAE)')
    parser.set_defaults(norm_pix_loss=False)  # Align with if pretraining used it
    parser.add_argument('--mask_ratio', type=float, default=0.75)

    # Dataloader Params

    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=16)

    # LoRA params (decoder params in MaskedAutoencoderViT are defaults)
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.1)
    parser.add_argument('--lora_target_modules', type=str, default="qkv,proj", help="Comma-separated list of module names (suffixes like 'qkv') to target with LoRA in ViT blocks")

    # Training params
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--save_interval', type=int, default=5)
    parser.add_argument('--save_merged_model', action='store_true', help='Save the MAE model with LoRA weights merged')

    # W&B Params
    parser.add_argument('--use_wandb', action='store_true', help="Flag to enable W&B logging")
    parser.add_argument('--wandb_project', type=str, default="mae_lora_adaptation", help="W&B project name")
    parser.add_argument('--wandb_run_name', type=str, default=None, help="W&B run name (defaults to auto-generated)")
    parser.add_argument('--wandb_log_img_interval', type=int, default=1, help="Log images to W&B every X epochs")
    parser.add_argument('--wandb_num_log_imgs', type=int, default=4, help="Number of example images to log to W&B")

    args = parser.parse_args()
    # Update output_dir to be unique if wandb_run_name is set
    if args.use_wandb and args.wandb_run_name:
        args.output_dir = os.path.join(args.output_dir, args.wandb_run_name)

    os.makedirs(args.output_dir, exist_ok=True)
    adapt_mae_with_lora(args)
