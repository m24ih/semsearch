/// <reference types="@vicinae/api">

/*
 * This file is auto-generated from the extension's manifest.
 * Do not modify manually. Instead, update the `package.json` file.
 */

type ExtensionPreferences = {
  /** Daemon URL - Local HTTP endpoint of semsearch-daemon */
	"daemonUrl"?: string;
}

declare type Preferences = ExtensionPreferences

declare namespace Preferences {
  /** Command: Semantic Search */
	export type Search = Omit<ExtensionPreferences, never> & {
		
	}
}

declare namespace ToolPreferences {
  
}

declare namespace Arguments {
  /** Command: Semantic Search */
	export type Search = {
		
	}
}