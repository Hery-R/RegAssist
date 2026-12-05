# Versions de Terraform et du provider Azure (épinglées).
# Ce dossier est validé en CI (terraform validate) mais n'a jamais été appliqué.
terraform {
  required_version = ">= 1.6"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }
}

provider "azurerm" {
  features {}
  subscription_id = var.subscription_id
}
